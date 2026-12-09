const find = (id) => document.getElementById(id);
const batch = find("batch");
const okrug = find("okrug");
const district = find("district");
const initialBatch = new URLSearchParams(location.search).get("run_id");
const nf = (digits) => new Intl.NumberFormat("ru-RU", {
  minimumFractionDigits: digits, maximumFractionDigits: digits,
});
const fmt = (value, digits = 0) => value == null ? "—" : nf(digits).format(value);
const signed = (value, digits = 2) => value == null ? "—" : (value > 0 ? "+" : "") + fmt(value, digits);
const delta = (a, b) => a == null || b == null ? null : a - b;
const labels = {
  area_sqm: "Площадь", metro_time_min: "Время до метро", okrug: "Округ",
  repair_type: "Вид ремонта", district_group: "Группа районов", rooms: "Число комнат",
  building_era: "Период постройки", in_residential_complex: "Жилой комплекс",
};
let requestId = 0;

function element(tag, value, css) {
  const item = document.createElement(tag);
  item.textContent = value;
  if (css) item.className = css;
  return item;
}

function options(select, choices, chosen) {
  select.replaceChildren(...choices.map(([value, name]) => new Option(name, value)));
  select.value = String(chosen ?? "");
}

function renderTable(target, heads, rows, numeric = []) {
  const table = document.createElement("table");
  const header = table.createTHead().insertRow();
  heads.forEach((head, i) => header.append(element("th", head, numeric.includes(i) ? "number" : "")));
  const body = table.createTBody();
  for (const row of rows) {
    const tr = body.insertRow();
    row.forEach((value, i) => tr.append(element("td", value, numeric.includes(i) ? "number" : "")));
  }
  target.replaceChildren(table);
}

function cards(now, prev) {
  const a = now.local ?? now;
  const b = prev?.local ?? prev;
  const rateChange = a.change ?? a.median_change;
  const versusPrevious = (n, units, digits=2) =>
    n == null ? "Первый расчёт" : "К прошлой порции " + signed(n,digits) + units;
  const values = [
    ["Ставка, руб./м²", fmt(a.median), prev ? versusPrevious(rateChange, " %") :
      rateChange == null ? "Первый расчёт" : "К исходной части " + signed(rateChange) + " %"],
    ["Объявления", fmt(a.batch_n ?? now.rows_out), versusPrevious(delta(a.batch_n ?? now.rows_out, b?.batch_n ?? prev?.rows_out), "", 0)],
    ["Исключено, %", fmt(now.excluded_pct, 2), versusPrevious(delta(now.excluded_pct, prev?.excluded_pct), " п. п.")],
    ["Выше прогноза, %", fmt(a.over_pct, 2), versusPrevious(delta(a.over_pct, b?.over_pct), " п. п.")],
    ["MAPE, %", fmt(a.mape, 2), versusPrevious(delta(a.mape, b?.mape), " п. п.")],
    ["В допуске ±10 %, %", fmt(a.hit10, 2), versusPrevious(delta(a.hit10, b?.hit10), " п. п.")],
  ];  find("cards").replaceChildren(...values.map(([label, value, change]) => {
    const card = element("article", "", "card");
    card.append(element("h2", label), element("span", value, "value"), element("small", change));
    return card;
  }));
}

function graph(target, rows, key, precision, limit) {
  const selected = rows.map((row) => [row.batch.replace(".csv", ""), (row.local ?? row)[key]]);
  const valid = selected.filter(([, value]) => Number.isFinite(value));
  if (!valid.length) {
    target.replaceChildren(element("p", "Для выбранной группы нет значений."));
    return;
  }
  const ns = "http://www.w3.org/2000/svg";
  const svgEl = (tag, attrs, value) => {
    const item = document.createElementNS(ns, tag);
    for (const [k,v] of Object.entries(attrs)) item.setAttribute(k, v);
    if (value !== undefined) item.textContent = value;
    return item;
  };
  const names = valid.map(([, value]) => value);
  if (limit != null) names.push(limit);
  const low = Math.min(...names);
  const high = Math.max(...names);
  const margin = Math.max((high - low) * 0.17, high * 0.003);
  const y = (v) => 120 - (v - low + margin) * 100 / (high - low + 2 * margin);
  const x = (i) => 68 + i * (410 / Math.max(1, selected.length - 1));
  const svg = svgEl("svg", {viewBox:"0 0 530 155", role:"img", "aria-label":target.previousElementSibling.textContent});
  for (const v of [...new Set([low,(low+high)/2,high])]) {
    svg.append(svgEl("line",{x1:45,x2:515,y1:y(v),y2:y(v),stroke:"#dce7e7"}),
      svgEl("text",{x:42,y:y(v)+4,"text-anchor":"end"},fmt(v,precision)));
  }
  if (limit != null) {
    svg.append(svgEl("line",{x1:45,x2:515,y1:y(limit),y2:y(limit),stroke:"#a65712","stroke-dasharray":"5 4"}),
      svgEl("text",{x:260,y:y(limit)-7,"text-anchor":"middle"},"порог "+fmt(limit,precision)+" %"));
  }
  const points = selected.map(([, v],i) => Number.isFinite(v) ? [x(i),y(v),v] : null);
  let group = [];
  for (const point of [...points,null]) {
    if (point) { group.push(point); continue; }
    if (group.length > 1) svg.append(svgEl("polyline",{points:group.map(([a,b])=>a+","+b).join(" "),
      fill:"none",stroke:"#136c73","stroke-width":3}));
    group = [];
  }
  points.forEach((pt,i) => {
    svg.append(svgEl("text",{x:x(i),y:145,"text-anchor":"middle"},selected[i][0]));
    if (pt) svg.append(svgEl("circle",{cx:pt[0],cy:pt[1],r:4.5,fill:"#136c73"}),
      svgEl("text",{x:pt[0],y:pt[1]-11,"text-anchor":"middle",class:"point-value"},fmt(pt[2],precision)));
  });
  target.replaceChildren(svg);
}

function details(data) {
  const {current: now, actions, quality, factors, repair} = data;
  renderTable(find("actions"), ["Объявление","Район","Ставка","Прогноз","Разница, %"],
    actions.slice(0, 5).map((r) => [r.offer_id,r.district,fmt(r.ppm),fmt(r.prediction),signed(r.deviation_pct,1)]), [0,2,3,4]);
  if (!actions.length) find("actions").append(element("p","Объявлений для проверки нет."));
  const checks = [
    ["Строки на входе", fmt(now.rows_in)],
    ["Исключено после проверок", fmt(quality.excluded)],
    ["Повторы из истории, Q-02", fmt(quality["Q-02_historical"])],
    ["Вне границ ставки, Q-05", fmt(quality["Q-05_ppm_out_of_bounds"])],
    ["Неизвестный район, Q-08", fmt(quality["Q-08_district_unknown"])],
    ...Object.entries(now.psi).map(([field,value]) => ["PSI. " + (labels[field] ?? field), fmt(value,3)]),
  ];
  renderTable(find("checks"), ["Показатель","Значение"], checks, [1]);
  find("interpretation").hidden = !district.value;
  renderTable(find("factors"), ["Признак","Средний |SHAP|","Объявлений"],
    factors.map((r)=>[labels[r.feature] ?? r.feature,fmt(r.importance,3),fmt(r.n)]), [1,2]);
  if (!factors.length) find("factors").append(element("p","Для рейтинга нужно не менее 20 объявлений района в порции."));
  find("premium").textContent = repair
    ? "Разница вклада дизайнерского и косметического ремонта " + signed(repair.premium,0) +
      " руб./м². В группах " + repair.design_n + " и " + repair.cosmetic_n + " объявлений."
    : "Для премии за ремонт нужно не менее 10 объявлений каждого из двух видов ремонта.";
}

async function refresh() {
  const serial = ++requestId;
  const params = new URLSearchParams();
  if (batch.value || initialBatch) params.set("run_id", batch.value || initialBatch);
  if (okrug.value) params.set("okrug", okrug.value);
  if (district.value) params.set("district", district.value);
  try {
    const response = await fetch("/metrics?" + params);
    const data = await response.json();
    if (serial !== requestId) return;
    if (!response.ok) throw Error(data.detail ?? "Не удалось загрузить показатели.");
    if (!data.current) throw Error("Нет обработанных порций.");
    const now = data.current;
    options(batch,data.batches.map((r)=>[r.id,r.name.replace(".csv","")]),now.run_id);
    const regions = data.regions;
    options(okrug,[["","Все округа"],...Array.from(new Set(regions.map((r)=>r.okrug)),(name)=>[name,name])],okrug.value);
    const areas = new Set(regions.filter((r)=>!okrug.value || r.okrug===okrug.value).map((r)=>r.district));
    options(district,[["","Все районы"],...Array.from(areas,(name)=>[name,name])],district.value);
    find("snapshot").textContent = "Данные на " + now.as_of.replace(/^([0-9]{4})-([0-9]{2})-([0-9]{2})/,"$3.$2.$1") +
      " · Модель порции " + now.version + " · Активная версия " + data.active;
    const notice = find("alerts");
    notice.classList.toggle("warning",now.alerts.length > 0);
    notice.replaceChildren(element("strong",now.retrain ? "Нужно проверить качество модели" :
      now.alerts.length ? "Показатели требуют внимания" : "Пороговые нарушения не выявлены"));
    if (now.alerts.length) {
      const list = element("ul","");
      list.append(...now.alerts.map((message)=>element("li",message)));
      notice.append(list);
    }
    cards(now,data.history.at(-2));
    graph(find("rates"),data.history,"median",0);
    graph(find("quality"),data.history,"mape",2,now.local ? null : now.mape_limit);
    details(data);
    find("error").hidden = true;
    find("dashboard").hidden = false;
  } catch (error) {
    if (serial !== requestId) return;
    find("error").textContent = error.message;
    find("error").hidden = false;
    find("dashboard").hidden = true;
  }
}
batch.addEventListener("change",()=>{district.value = ""; okrug.value = ""; refresh();});
okrug.addEventListener("change",()=>{district.value = ""; refresh();});
district.addEventListener("change",refresh);
refresh();
