// 搜尋核心（純計算、不碰畫面）：由 Python 的 src/retrieval.py 與 src/nlq.py 移植。
// 查詢向量由 clip.js 在瀏覽器中算好後傳進來。

// ---------------- 食材詞彙 ----------------
export class Lexicon {
  constructor(lex) {
    this.alias = lex.alias;                       // 別名 → 標準食材名
    this.aliasKeys = Object.keys(lex.alias).sort((a, b) => b.length - a.length);
    this.groups = Object.fromEntries(Object.entries(lex.groups).map(([k, v]) => [k, new Set(v)]));
    this.meat = new Set(lex.meat);
    this.pantry = new Set(lex.pantry);
    this.lowKcal = lex.lowKcal;
    this.categoryRules = lex.categoryRules || [];
    this.tagRules = lex.tagRules || [];
    this.regions = lex.regions || [];
    this.notSpicy = lex.notSpicy;
    this.spicyIngredients = lex.spicyIngredients || [];
    // 群組詞與食材別名一起「由長到短」比對，避免「肉」搶走「鴨肉」
    this.allKeys = [...new Set([...Object.keys(this.groups), ...this.aliasKeys])]
      .sort((a, b) => b.length - a.length || (a < b ? -1 : a > b ? 1 : 0));
  }

  canonical(text) {
    for (const a of this.aliasKeys) if (text.includes(a)) return this.alias[a];
    return null;
  }

  findIngredients(text) {
    const found = [];
    let t = text;
    for (const a of this.aliasKeys) {
      if (t.includes(a)) {
        const c = this.alias[a];
        if (!found.includes(c)) found.push(c);
        t = t.split(a).join("　");
      }
    }
    return found;
  }
}

// ---------------- 自然語言條件（加分項 1） ----------------
const NEG = "(?:不要|不含|不加|不吃|沒有|避開|除了)";
const CN = { 一: 1, 兩: 2, 二: 2, 三: 3, 四: 4, 五: 5, 六: 6, 八: 8, 十: 10 };
const esc = (s) => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");

// 與 Python nlq._HARD 相同
const HAVE = "(?<![沒所])有";
const HARD = "(?:含有?|要有|一定要|必須|使用|採用|(?<![不享食])用)[^，,。；;]{0,8}";

// 中文數字 → 數值：「三百」「三百五」「兩千五」「十五」（與 Python _cn 相同）
const CN_DIGIT = { 零: 0, 一: 1, 二: 2, 兩: 2, 三: 3, 四: 4, 五: 5, 六: 6, 七: 7, 八: 8, 九: 9 };
const CN_UNIT = { 十: 10, 百: 100, 千: 1000 };
function cn(s) {
  if (/^\d+(?:\.\d+)?$/.test(s)) return +s;
  let total = 0, cur = 0, last = 1;
  for (const ch of s) {
    if (ch in CN_DIGIT) cur = CN_DIGIT[ch];
    else if (ch in CN_UNIT) { last = CN_UNIT[ch]; total += (cur || 1) * last; cur = 0; }
    else return null;
  }
  if (cur) total += cur * (last >= 100 ? last / 10 : 1);
  return total || null;
}
const numOf = (s) => { const v = cn(s); return v ? Math.trunc(v) : 1; };

// 熱量與時間的說法（與 Python nlq.py 相同）
const NUM = "(\\d+(?:\\.\\d+)?|[零一二兩三四五六七八九十百千]+)";
const KUNIT = "(?:大卡|千卡|卡路里|kcal|Kcal|KCAL|cal|卡)";
const LESS = "(?:不要超過|不超過|低於|少於|小於|不到|最多|在)";
const MORE = "(?:高於|多於|超過|大於|至少)";
const LE = "(?:以內|以下|之內|內)";
const GE = "(?:以上|起跳)";
const KCTX = "(熱量[^\\d零一二兩三四五六七八九十百千，,。；;]{0,4}?)?";
const KCAL_RANGE = KCTX + NUM + "\\s*(" + KUNIT + ")?\\s*(?:到|至|~|～|-|－)\\s*" + NUM + "\\s*(" + KUNIT + ")?";
const KCAL_ONE = KCTX + "(" + LESS + "|" + MORE + ")?\\s*" + NUM + "\\s*(" + KUNIT + ")?\\s*(" + LE + "|" + GE + ")?";
const HOUR = "(" + LESS + ")?\\s*(\\d+(?:\\.\\d+)?|[一二兩三四五六七八九十]+)?\\s*個?\\s*(半)?\\s*(?:小時|鐘頭)\\s*(半)?\\s*(" + LE + ")?";

function kcalConditions(q) {
  for (const m of q.matchAll(new RegExp(KCAL_RANGE, "g"))) {
    if (m[1] || m[3] || m[5]) {
      const a = cn(m[2]), b = cn(m[4]);
      if (a && b) return [Math.min(a, b), Math.max(a, b)];
    }
  }
  let lo = null, hi = null;
  for (const m of q.matchAll(new RegExp(KCAL_ONE, "g"))) {
    const [, ctx, word, num, unit, suf] = m;
    const v = num ? cn(num) : null;
    if (!v || !(ctx || unit)) continue;
    let up;
    if (suf) up = ["以內", "以下", "之內", "內"].includes(suf);
    else if (word && word !== "在") up = !new RegExp("^" + MORE + "$").test(word);
    else continue;
    if (up) hi = v; else lo = v;
  }
  return [lo, hi];
}
function hours(q) {
  for (const m of q.matchAll(new RegExp(HOUR, "g"))) {
    const [, word, num, half1, half2, suf] = m;
    if (!(word || suf) || !(num || half1)) continue;
    const h = num ? cn(num) || 0 : 0;
    return Math.round(h * 60 + (half1 || half2 ? 30 : 0)) || null;
  }
  return null;
}

export function parse(query, lex) {
  const c = { minServings: null, maxTime: null, maxKcal: null, minKcal: null, vegetarian: false,
              include: [], require: [], exclude: new Set(), categories: [], excludeCats: [], excludeTags: [], tagRules: [], regions: [], cleanText: "" };
  let q = query;

  // 「不辣」「怕辣」→ 排除辣的料理（與 Python 相同）
  const sp = q.match(new RegExp(lex.notSpicy));
  if (sp) {
    c.excludeTags.push("辣");
    lex.spicyIngredients.forEach((x) => c.exclude.add(x));
    q = q.split(sp[0]).join(" ");
  }

  for (const m of [...q.matchAll(new RegExp(NEG + "(?!太|超過)([^，,。；;\\s的]{1,12})", "g"))]) {
    // 「不含花生和蛋」「不吃牛肉也不吃羊肉」→ 拆成一段一段
    for (let span of m[1].split(new RegExp("[和或跟與、]|也|" + NEG))) {
      for (const [pattern, , tags] of lex.tagRules) {   // 「不要油炸」→ 排除有油炸標籤的
        if (new RegExp(pattern).test(span)) {
          tags.forEach((t) => { if (!c.excludeTags.includes(t)) c.excludeTags.push(t); });
          span = span.replace(new RegExp(pattern, "g"), " ");
        }
      }
      for (const [pattern, cat] of lex.categoryRules) {   // 「不要湯的」→ 排除整個分類
        if (new RegExp(pattern).test(span) && !c.excludeCats.includes(cat)) c.excludeCats.push(cat);
      }
      // 群組與食材「由長到短」比對並移除，避免「牛肉」裡的「肉」把所有肉都排除
      for (const key of lex.allKeys) {
        if (!span.includes(key)) continue;
        if (lex.groups[key]) lex.groups[key].forEach((x) => c.exclude.add(x));
        else c.exclude.add(lex.alias[key]);
        span = span.split(key).join(" ");
      }
    }
    q = q.split(m[0]).join(" ");
  }

  // 拿掉否定句後的查詢，給 CLIP 用（CLIP 看不懂「不要」）；與 Python clean_text 相同
  c.cleanText = q.replace(/\s+/g, " ").replace(/^[ ，,、的]+|[ ，,、的]+$/g, "");

  let m;
  if ((m = q.match(/(\d+|[一兩二三四五六八十])\s*(?:個人|人份|人|位)/))) c.minServings = /\d/.test(m[1]) ? +m[1] : CN[m[1]] ?? 1;
  let h;
  if ((m = q.match(new RegExp("(?:不超過|不要超過|少於|低於|小於|在)\\s*" + NUM + "\\s*分")) || q.match(new RegExp(NUM + "\\s*分鐘?\\s*(?:以內|內|以下|之內)")))) c.maxTime = numOf(m[1]);
  else if ((h = hours(q))) c.maxTime = h;
  else if (/快速|很快|簡單快/.test(q)) c.maxTime = 30;
  if (/熱量不(?:要|會)?太高|低熱量|低卡|清淡|減肥|減脂/.test(q)) c.maxKcal = lex.lowKcal;
  const [lo, hi] = kcalConditions(q);
  if (hi) c.maxKcal = hi;
  if (lo) c.minKcal = lo;
  if (/素食|吃素|蔬食|全素|蛋奶素/.test(q)) c.vegetarian = true;

  let cq = q;
  for (const [pattern, cat] of lex.categoryRules || []) {
    const re = new RegExp(pattern, "g");
    if (re.test(cq)) {
      if (!c.categories.includes(cat)) c.categories.push(cat);
      cq = cq.replace(new RegExp(pattern, "g"), " ");
    }
  }

  // 料理特色與地區（與 Python 相同）
  for (const [pattern, name, tags] of lex.tagRules) {
    if (new RegExp(pattern).test(q) && !c.tagRules.some(([n]) => n === name)) c.tagRules.push([name, tags]);
  }
  c.regions = lex.regions.filter((g) => q.includes(g));

  let rest = q.split("下飯").join(" "); // 「下飯」是形容詞，不是要有飯
  for (const key of lex.allKeys) {
    if (!rest.includes(key)) continue;
    const hard = new RegExp(HARD + esc(key)).test(rest) || new RegExp(HAVE + esc(key)).test(rest);
    const isGroup = key in lex.groups;
    const name = isGroup ? key : lex.alias[key];
    const members = isGroup ? lex.groups[key] : new Set([name]);
    if (![...c.include, ...c.require].some(([n]) => n === name)) (hard ? c.require : c.include).push([name, members]);
    rest = rest.split(key).join(" ");
  }
  return c;
}

export function describe(c) {
  const d = [];
  if (c.minServings) d.push(`份量 ≥ ${c.minServings} 人`);
  if (c.maxTime) d.push(`製作時間 ≤ ${c.maxTime} 分鐘`);
  if (c.minKcal && c.maxKcal) d.push(`每人份 ${Math.round(c.minKcal)}–${Math.round(c.maxKcal)} kcal`);
  else if (c.maxKcal) d.push(`每人份 ≤ ${Math.round(c.maxKcal)} kcal`);
  else if (c.minKcal) d.push(`每人份 ≥ ${Math.round(c.minKcal)} kcal`);
  if (c.vegetarian) d.push("素食（不含肉類海鮮）");
  for (const [n] of c.require) d.push(`必須含${n}`);
  if (c.exclude.size) d.push("不含 " + [...c.exclude].sort().join("、"));
  for (const cat of c.excludeCats) d.push(cat === SOUP ? "不要有湯的料理（湯羹、湯麵都排除）" : `不要${cat}類`);
  for (const t of c.excludeTags) d.push(`不要${t}的料理`);
  if (c.include.length) d.push("偏好食材（加分）：" + c.include.map(([n]) => n).join("、"));
  if (c.categories.length) d.push("偏好分類（加分）：" + c.categories.join("、"));
  if (c.tagRules.length) d.push("偏好特色（加分）：" + c.tagRules.map(([n]) => n).join("、"));
  if (c.regions.length) d.push("偏好地區（加分）：" + c.regions.join("、"));
  return d;
}

const isEmpty = (c) => !(c.minServings || c.maxTime || c.maxKcal || c.minKcal || c.vegetarian || c.require.length || c.exclude.size || c.excludeCats.length || c.excludeTags.length);
const SOUP = "湯羹";
// 不要湯：湯羹分類、有「湯／羹」標籤的、菜名有湯或羹的都排除（與 Python is_excluded_category 相同）
const excludedCat = (r, cats) => cats.includes(r.category) || (cats.includes(SOUP)
  && ((r.tags || []).includes("湯") || (r.tags || []).includes("羹") || /湯(?!圓)|羹/.test(r.name)));

function check(r, ings, c, lex) {
  const why = [];
  if (c.minServings) { if (r.servings < c.minServings) return null; why.push(`份量 ${r.servings} 人份`); }
  if (c.maxTime) { if (r.time_min == null || r.time_min > c.maxTime) return null; why.push(`製作時間 ${r.time_min} 分鐘`); }
  if (c.maxKcal || c.minKcal) {
    const k = r.nutrition.per_serving.kcal;
    if (c.maxKcal && k > c.maxKcal) return null;
    if (c.minKcal && k < c.minKcal) return null;
    why.push(`每人份約 ${Math.round(k)} kcal`);
  }
  if (c.vegetarian) { if ([...ings].some((x) => lex.meat.has(x))) return null; why.push("不含肉類海鮮"); }
  for (const [n, members] of c.require) {
    const hit = [...ings].filter((x) => members.has(x));
    if (!hit.length) return null;
    why.push(`含${n}（${hit.sort().join("、")}）`);
  }
  // 排除時也比對名稱包含關係：不含「花生」→ 生花生、花生粉也排除（與 Python 相同）
  if ([...ings].some((x) => [...c.exclude].some((e) => x.includes(e)))) return null;
  if (c.excludeCats.length && excludedCat(r, c.excludeCats)) return null;
  if (c.excludeTags.some((t) => (r.tags || []).includes(t))) return null;
  return why;
}

// 與 check 相同的條件，但列出「沒通過的是哪幾項」，給「為什麼沒有這道菜」用
function failedConditions(r, ings, c, lex) {
  const out = [];
  const k = r.nutrition.per_serving.kcal;
  if (c.minServings && r.servings < c.minServings) out.push(`份量只有 ${r.servings} 人份，少於 ${c.minServings} 人`);
  if (c.maxTime && (r.time_min == null || r.time_min > c.maxTime)) out.push(`製作時間約 ${r.time_min ?? "?"} 分鐘，超過 ${c.maxTime} 分鐘`);
  if (c.maxKcal && k > c.maxKcal) out.push(`每人份約 ${Math.round(k)} kcal，超過 ${Math.round(c.maxKcal)} kcal`);
  if (c.minKcal && k < c.minKcal) out.push(`每人份約 ${Math.round(k)} kcal，低於 ${Math.round(c.minKcal)} kcal`);
  if (c.vegetarian) { const m = [...ings].filter((x) => lex.meat.has(x)); if (m.length) out.push(`含有肉類或海鮮（${m.sort().join("、")}），不是素食`); }
  for (const [n, members] of c.require) if (![...ings].some((x) => members.has(x))) out.push(`沒有必須的食材「${n}」`);
  const ex = [...ings].filter((x) => [...c.exclude].some((e) => x.includes(e)));
  if (ex.length) out.push(`含有要排除的食材（${ex.sort().join("、")}）`);
  if (c.excludeCats.length && excludedCat(r, c.excludeCats)) out.push(`屬於要排除的類型（${c.excludeCats.join("、")}）`);
  const tg = c.excludeTags.filter((t) => (r.tags || []).includes(t));
  if (tg.length) out.push(`有要排除的特色（${tg.join("、")}）`);
  return out;
}

// ---------------- 數學工具 ----------------
function zscore(x) {
  const ok = x.map((v) => !Number.isNaN(v));
  const vals = x.filter((_, i) => ok[i]);
  const out = new Float64Array(x.length);
  if (vals.length > 1) {
    const mean = vals.reduce((a, b) => a + b, 0) / vals.length;
    const sd = Math.sqrt(vals.reduce((a, b) => a + (b - mean) ** 2, 0) / vals.length);
    if (sd > 1e-9) x.forEach((v, i) => { if (ok[i]) out[i] = (v - mean) / sd; });
  }
  return Array.from(out); // 缺值（例如沒有照片）→ 0，等於「中性」
}

const LABEL = { "text→image": "查詢文字與料理照片相似", "text→text": "查詢文字與料理描述相似",
                "image→image": "上傳照片與料理照片外觀相似", "image→text": "上傳照片與料理描述相符" };

// ---------------- 搜尋引擎 ----------------
export class Engine {
  constructor(site, buffer) {
    this.site = site;
    this.recipes = site.recipes;
    this.lex = new Lexicon(site.lexicon);
    this.N = this.recipes.length;
    const { dim, nText, nImg, imgOwner, imgPaths } = site.index;
    const all = new Float32Array(buffer);
    this.dim = dim;
    this.textEmb = all.subarray(0, nText * dim);
    this.imgEmb = all.subarray(nText * dim, (nText + nImg) * dim);
    this.nImg = nImg;
    this.imgOwner = imgOwner;
    this.imgPaths = imgPaths;
    this.ingSets = this.recipes.map((r) => new Set(r.ingredients.map((i) => i.name)));
    const iw = site.ingredientWeight || { mainShare: 0.1, minorCredit: 0.4, liquids: ["高湯"] };
    const liquids = new Set(iw.liquids);
    // 與 Python 版 _ingredient_weights 相同：主要食材 1 分、配料 minorCredit 分
    this.ingWeight = this.recipes.map((r) => {
      const total = r.ingredients.filter((i) => !liquids.has(i.name)).reduce((a, i) => a + (i.g || 0), 0) || 1;
      const out = new Map();
      for (const i of r.ingredients) {
        // 與 Python _in_name 相同：食材出現在菜名裡就算主角
        const inName = r.name.includes(i.name) || (i.name.length === 2 && i.name.endsWith("肉") && r.name.includes(i.name[0]));
        const v = (i.g || 0) / total >= iw.mainShare || inName ? 1 : iw.minorCredit;
        out.set(i.name, Math.max(out.get(i.name) || 0, v));
      }
      return out;
    });
    this.idToIdx = Object.fromEntries(this.recipes.map((r, i) => [r.id, i]));
  }

  dot(mat, row, q) {
    let s = 0;
    const o = row * this.dim;
    for (let k = 0; k < this.dim; k++) s += mat[o + k] * q[k];
    return s;
  }

  maxOverImages(q) {
    const best = new Array(this.N).fill(NaN);
    const path = new Array(this.N).fill(null);
    for (let j = 0; j < this.nImg; j++) {
      const s = this.dot(this.imgEmb, j, q);
      const o = this.imgOwner[j];
      if (Number.isNaN(best[o]) || s > best[o]) { best[o] = s; path[o] = this.imgPaths[j]; }
    }
    return [best, path];
  }

  textSims(q) { return this.recipes.map((_, i) => this.dot(this.textEmb, i, q)); }

  ingredientScore(c) {
    const groups = [...c.include, ...c.require];
    if (!groups.length) return new Array(this.N).fill(0);
    return this.ingSets.map((s, r) => {
      const wt = this.ingWeight[r];
      let sum = 0;
      for (const [, m] of groups) {
        let best = 0;
        for (const x of s) if (m.has(x)) best = Math.max(best, wt.get(x) || 0);
        sum += best;
      }
      return sum / groups.length;
    });
  }

  /** 計算每道菜的總分（search 與 diagnose 共用）。pureClip：只用 CLIP 相似度，不解析條件、不加分。 */
  score({ text = null, qText = null, qImage = null, alpha = this.site.alpha, weights = this.site.weights, pureClip = false }) {
    const total = new Array(this.N).fill(0);
    const parts = {};
    let bestImg = new Array(this.N).fill(null);
    let cond = parse("", this.lex);
    if (pureClip) weights = { text_to_image: 0.5, text_to_text: 0.5, ingredient: 0 };

    if (text && qText) {
      if (!pureClip) cond = parse(text, this.lex);
      let p;
      [parts["text→image"], p] = this.maxOverImages(qText);
      bestImg = p;
      parts["text→text"] = this.textSims(qText);
      if (!pureClip) parts["ingredient"] = this.ingredientScore(cond);
      const zi = zscore(parts["text→image"]), zt = zscore(parts["text→text"]);
      const zg = pureClip ? new Array(this.N).fill(0) : zscore(parts["ingredient"]);
      const a = qImage ? alpha : 1;
      const bonus = this.site.categoryBonus ?? 0.5;
      for (let i = 0; i < this.N; i++) {
        let ts = weights.text_to_image * zi[i] + weights.text_to_text * zt[i] + weights.ingredient * zg[i];
        if (!pureClip) {
          if (cond.categories.includes(this.recipes[i].category)) ts += bonus;
          ts += this.featureBonus(cond, i);
        }
        total[i] += a * ts;
      }
    }
    if (qImage) {
      let p;
      [parts["image→image"], p] = this.maxOverImages(qImage);
      parts["image→text"] = this.textSims(qImage);
      if (!(text && qText)) bestImg = p;
      const zi = zscore(parts["image→image"]), zt = zscore(parts["image→text"]);
      const a = text && qText ? 1 - alpha : 1;
      for (let i = 0; i < this.N; i++) total[i] += a * (0.7 * zi[i] + 0.3 * zt[i]);
    }
    return { total, parts, bestImg, cond };
  }

  /** text/qText：文字查詢與其向量；qImage：上傳照片的向量。 */
  search({ text = null, qText = null, qImage = null, alpha = this.site.alpha, topK = 6, useFilters = true, weights = this.site.weights, pureClip = false }) {
    const info = { conditions: [], note: "" };
    const { total, parts, bestImg, cond } = this.score({ text, qText, qImage, alpha, weights, pureClip });
    if (text && qText && !pureClip) info.conditions = describe(cond);
    if (!Object.keys(parts).length) return { results: [], info };
    if (pureClip) useFilters = false;

    const order = [...total.keys()].sort((a, b) => total[b] - total[a]);
    const passed = new Map();
    if (useFilters && !isEmpty(cond)) {
      for (let i = 0; i < this.N; i++) {
        const why = check(this.recipes[i], this.ingSets[i], cond, this.lex);
        if (why) passed.set(i, why);
      }
      if (!passed.size) info.note = "沒有料理完全符合條件，以下為放寬條件後的最接近結果。";
    }
    const wanted = [...cond.include, ...cond.require];
    if (wanted.length && !info.note) {
      const pool = order.filter((i) => !passed.size || passed.has(i));
      const miss = wanted.filter(([, m]) => !pool.some((i) => [...this.ingSets[i]].some((x) => m.has(x)))).map(([n]) => n);
      if (miss.length) info.note = `符合其他條件的料理中，沒有含「${miss.join("、")}」的，以下為最接近的結果。`;
    }
    const candidates = passed.size ? order.filter((i) => passed.has(i)) : order;
    const results = candidates.slice(0, topK).map((i) => ({
      recipe: this.recipes[i],
      score: total[i],
      parts: Object.fromEntries(Object.entries(parts).map(([k, v]) => [k, Number.isNaN(v[i]) ? null : +v[i].toFixed(3)])),
      // 各分量在全部料理中的名次（1 = 最高），給介面畫分數條用
      ranks: Object.fromEntries(Object.entries(parts).map(([k, v]) => [k, Number.isNaN(v[i]) ? null : v.filter((x) => x > v[i]).length + 1])),
      reasons: this.explain(i, parts, cond, passed.get(i) || []),
      image: bestImg[i],
    }));
    return { results, info };
  }

  /** 這道菜違反了查詢的哪些條件（給「搜尋對照」標出純 CLIP 結果中不符合的）。 */
  violations(id, text) {
    const i = this.idToIdx[id];
    const c = parse(text || "", this.lex);
    return isEmpty(c) ? [] : failedConditions(this.recipes[i], this.ingSets[i], c, this.lex);
  }

  /** 為什麼沒有這道菜：被哪個條件排除，或排第幾名、哪一項分數拉低了它。 */
  diagnose(args, id) {
    const i = this.idToIdx[id];
    if (i == null) return null;
    const topK = args.topK ?? 6;
    const { total, parts, cond } = this.score(args);
    const r = this.recipes[i];
    const useFilters = args.useFilters !== false && !isEmpty(cond);
    const failed = useFilters ? failedConditions(r, this.ingSets[i], cond, this.lex) : [];
    const order = [...total.keys()].sort((a, b) => total[b] - total[a]);
    const passIdx = useFilters ? order.filter((j) => !failedConditions(this.recipes[j], this.ingSets[j], cond, this.lex).length) : order;
    // 沒有任何料理符合時，搜尋會放寬條件，直接用全部排序
    const pool = passIdx.length ? passIdx : order;
    const rank = pool.indexOf(i) + 1;
    // 全部料理同分的分量（例如查詢沒提到食材時的「食材命中」）不列出，名次沒有意義
    const compRanks = Object.entries(parts).filter(([, v]) => !Number.isNaN(v[i]) && Math.max(...v.filter((x) => !Number.isNaN(x))) > Math.min(...v.filter((x) => !Number.isNaN(x))))
      .map(([k, v]) => ({ key: k, value: v[i], rank: v.filter((x) => x > v[i]).length + 1 }));
    return { recipe: r, hasConditions: useFilters, failed: passIdx.length ? failed : [], rank: failed.length && passIdx.length ? null : rank,
             pool: pool.length, topK, shown: rank > 0 && rank <= topK && !(failed.length && passIdx.length), compRanks, cutoff: pool.slice(0, topK).map((j) => this.recipes[j].name) };
  }

  // 料理特色（標籤）與地區加分，與 Python _feature_bonus 相同
  featureBonus(cond, i) {
    const r = this.recipes[i], tags = new Set(r.tags || []);
    let b = 0;
    for (const [, t] of cond.tagRules) if (t.some((x) => tags.has(x))) b += this.site.tagBonus ?? 0.5;
    if (cond.regions.includes(r.region)) b += this.site.regionBonus ?? 0.8;
    // 要求低熱量：在符合上限的料理中，熱量越低加分越多（與 Python 相同）
    if (cond.maxKcal) b += (this.site.kcalBonus ?? 0.8) * Math.min(1, Math.max(0, 1 - r.nutrition.per_serving.kcal / cond.maxKcal));
    return b;
  }

  // 給 CLIP 編碼的文字：拿掉否定句（CLIP 看不懂「不要」）
  clipText(text) {
    return parse(text, this.lex).cleanText || "台灣料理";
  }

  // 加分項 4：Explainable Retrieval
  explain(i, parts, c, condWhy) {
    const out = [];
    for (const [k, v] of Object.entries(parts)) {
      if (k === "ingredient" || Number.isNaN(v[i])) continue;
      const rank = v.filter((x) => x > v[i]).length + 1;
      if (rank <= 3) out.push(`${LABEL[k]}（cos=${v[i].toFixed(3)}，全資料第 ${rank} 名）`);
    }
    const s = this.ingSets[i];
    const hit = [...c.include, ...c.require]
      .map(([n, m]) => [n, [...s].filter((x) => m.has(x)).sort()])
      .filter(([, h]) => h.length);
    // 查詢詞和食材同名（鴨肉→鴨肉）只寫一次；群組詞才列出對應的食材（海鮮→蝦仁、花枝）
    if (hit.length) out.push("具有查詢提到的食材：" + hit.map(([n, h]) => (h.length === 1 && h[0] === n ? n : `${n}→${h.join("、")}`)).join("；"));
    if (c.categories.includes(this.recipes[i].category)) out.push(`屬於查詢提到的分類：${this.recipes[i].category}`);
    const tags = new Set(this.recipes[i].tags || []);
    const feats = c.tagRules.filter(([, t]) => t.some((x) => tags.has(x))).map(([n]) => n);
    if (feats.length) out.push("符合查詢提到的特色：" + feats.join("、"));
    if (c.regions.includes(this.recipes[i].region)) out.push(`是${this.recipes[i].region}的料理`);
    if (condWhy.length) out.push("符合條件：" + condWhy.join("、"));
    return out.length ? out : ["整體加權分數較高"];
  }

  // 加分項 2：從某道菜找外觀相似的料理
  similarTo(id, topK = 6) {
    const i = this.idToIdx[id];
    const own = [];
    for (let j = 0; j < this.nImg; j++) if (this.imgOwner[j] === i) own.push(j);
    let q, how;
    if (own.length) {
      q = new Float32Array(this.dim);
      for (const j of own) for (let k = 0; k < this.dim; k++) q[k] += this.imgEmb[j * this.dim + k];
      const n = Math.hypot(...q) || 1;
      q = q.map((v) => v / n);
      how = "照片外觀相似";
    } else {
      q = this.textEmb.subarray(i * this.dim, (i + 1) * this.dim);
      how = "與這道菜的描述相符的照片";
    }
    const [sim, best] = this.maxOverImages(q);
    sim[i] = NaN;
    return [...sim.keys()].filter((j) => !Number.isNaN(sim[j])).sort((a, b) => sim[b] - sim[a]).slice(0, topK)
      .map((j) => ({ recipe: this.recipes[j], score: sim[j], parts: { "image→image": +sim[j].toFixed(3) },
                     reasons: [`${how}（cos=${sim[j].toFixed(3)}）`], image: best[j] }));
  }

  // 加分項 3：冰箱食材推薦
  fridge(items, topK = 9) {
    const have = new Set(items.filter((h) => h.trim()).map((h) => this.lex.canonical(h) || h.trim()));
    const out = [];
    this.recipes.forEach((r, i) => {
      const main = [...this.ingSets[i]].filter((x) => !this.lex.pantry.has(x));
      if (!main.length) return;
      const got = main.filter((x) => have.has(x));
      // 依食材重要度加權（與 Python 版相同）：主要食材 1、配料 minorCredit
      const wt = this.ingWeight[i];
      const sum = (xs) => xs.reduce((a, x) => a + (wt.get(x) || 0), 0);
      out.push({ recipe: r, coverage: sum(got) / sum(main), have: got.sort(), missing: main.filter((x) => !have.has(x)).sort() });
    });
    out.sort((a, b) => b.coverage - a.coverage || a.missing.length - b.missing.length);
    return out.filter((d) => d.coverage > 0).slice(0, topK);
  }

  /** 再買一樣就能做：缺的食材（常備調味料除外）只剩一樣的料理，依那一樣食材分組。 */
  fridgeOneMore(items, topN = 3) {
    const have = new Set(items.filter((h) => h.trim()).map((h) => this.lex.canonical(h) || h.trim()));
    if (!have.size) return [];
    const by = new Map();
    this.recipes.forEach((r, i) => {
      const main = [...this.ingSets[i]].filter((x) => !this.lex.pantry.has(x));
      const miss = main.filter((x) => !have.has(x));
      if (miss.length === 1 && main.length > 1) {
        if (!by.has(miss[0])) by.set(miss[0], []);
        by.get(miss[0]).push(r);
      }
    });
    return [...by.entries()].sort((a, b) => b[1].length - a[1].length || (a[0] < b[0] ? -1 : 1)).slice(0, topN)
      .map(([ing, rs]) => ({ ingredient: ing, recipes: rs }));
  }

  /** 冰箱可以選的食材（常備調味料除外），依出現在幾道食譜排序。 */
  fridgeIngredients() {
    const cnt = new Map();
    this.ingSets.forEach((s) => s.forEach((x) => { if (!this.lex.pantry.has(x)) cnt.set(x, (cnt.get(x) || 0) + 1); }));
    return [...cnt.entries()].sort((a, b) => b[1] - a[1] || (a[0] < b[0] ? -1 : 1)).map(([name, n]) => ({ name, n }));
  }
}
