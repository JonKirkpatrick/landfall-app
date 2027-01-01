// The map to pick a region on.
const $ = id => document.getElementById(id);
const canvas = $("canvas"), pen = canvas.getContext("2d");
const TILE = 1024, COLOURS = { sea: "#c9dbe3", land: "#ece7d8", ink: "#1d2b36", region: "#b8431f" };
const view = { lat: 20, lon: 0, scale: 3 };   // Pixels per degree of latitude
let world = null, state = { regions: [], cells: [], largest: 60, job: { lines: [] } };
let chosen = null;      // The new region: { north, west, rows, cols }
let picked = null;      // The file name of an old one
let choosing = false, drag = null, pictures = new Map(), waiting = false;

// The same as wgs84() in recipe.py
function perDegree(lat) {
  const a = 6378137, e2 = 0.00669437999014, phi = lat * Math.PI / 180, curve = 1 - e2 * Math.sin(phi) ** 2, r = Math.PI / 180;
  return [r * a * (1 - e2) / curve ** 1.5, r * a * Math.cos(phi) / Math.sqrt(curve)];
}
const outline = c => {
  const [n, e] = perDegree(c.north - c.rows * TILE / 2 / 111320);
  return [c.north, c.west, c.north - c.rows * TILE / n, c.west + c.cols * TILE / e];
};

// The whole world is drawn flat. Closer up, degrees of longitude get as narrow as they are, so squares look square.
function narrow() {
  const t = Math.min(Math.max((view.scale - 15) / 60, 0), 1);
  return 1 + (Math.cos(view.lat * Math.PI / 180) - 1) * t * t * (3 - 2 * t);
}
const width = () => canvas.clientWidth, height = () => canvas.clientHeight;
const toScreen = (lat, lon) => [width() / 2 + (lon - view.lon) * view.scale * narrow(), height() / 2 - (lat - view.lat) * view.scale];
const toMap = (x, y) => [view.lat - (y - height() / 2) / view.scale, view.lon + (x - width() / 2) / view.scale / narrow()];

function keepInside() {
  view.scale = Math.min(Math.max(view.scale, Math.max(1, Math.min(width() / 360, height() / 180))), 20000);
  view.lat = Math.min(Math.max(view.lat, -85), 85);
  view.lon = Math.min(Math.max(view.lon, -180), 180);
}
function zoom(factor, x = width() / 2, y = height() / 2) {
  const [lat, lon] = toMap(x, y);
  view.scale *= factor;
  keepInside();
  for (let i = 0; i < 3; i++) {   // How narrow degrees are depends on where the middle ends up
    const [nowLat, nowLon] = toMap(x, y);
    view.lat += lat - nowLat;
    view.lon += lon - nowLon;
  }
  keepInside();
  draw();
}
function show([north, west, south, east], part = 0.6) {
  view.lat = (north + south) / 2;
  view.lon = (west + east) / 2;
  view.scale = Math.min(height() / (north - south), width() / (east - west) / Math.cos(view.lat * Math.PI / 180)) * part;
  keepInside();
  draw();
}

function prepare(shapes, steps) {
  return shapes.map(rings => {
    const path = new Path2D(), box = [Infinity, Infinity, -Infinity, -Infinity];
    for (const ring of rings) {
      let x = 0, y = 0;
      for (let i = 0; i < ring.length; i += 2) {
        x += ring[i]; y += ring[i + 1];
        const lon = x / steps, lat = y / steps;
        i ? path.lineTo(lon, lat) : path.moveTo(lon, lat);
        box[0] = Math.min(box[0], lon); box[1] = Math.min(box[1], lat);
        box[2] = Math.max(box[2], lon); box[3] = Math.max(box[3], lat);
      }
      path.closePath();
    }
    return { path, box };
  });
}

function picture(address) {
  let image = pictures.get(address);
  if (!image) {
    image = new Image();
    image.onload = draw;
    image.src = address;
    pictures.set(address, image);
  }
  return image.complete && image.naturalWidth ? image : null;
}

function draw() {
  if (waiting) return;
  waiting = true;
  requestAnimationFrame(() => { waiting = false; paint(); });
}

function box([north, west, south, east]) {
  const [x, y] = toScreen(north, west), [right, bottom] = toScreen(south, east);
  return [x, y, right - x, bottom - y];
}

function paint() {
  const ratio = devicePixelRatio || 1, w = width(), h = height();
  if (canvas.width !== Math.round(w * ratio) || canvas.height !== Math.round(h * ratio)) {
    canvas.width = Math.round(w * ratio);
    canvas.height = Math.round(h * ratio);
  }
  pen.setTransform(ratio, 0, 0, ratio, 0, 0);
  pen.fillStyle = COLOURS.sea;
  pen.fillRect(0, 0, w, h);
  const [top, left] = toMap(0, 0), [bottom, right] = toMap(w, h);
  if (!world) return;

  const sx = view.scale * narrow(), sy = view.scale;
  pen.setTransform(ratio * sx, 0, 0, -ratio * sy, ratio * (w / 2 - view.lon * sx), ratio * (h / 2 + view.lat * sy));
  for (const [shapes, colour] of [[world.land, COLOURS.land], [world.lakes, COLOURS.sea]]) {
    pen.fillStyle = colour;
    for (const { path, box: b } of shapes)
      if (b[0] < right && b[2] > left && b[1] < top && b[3] > bottom && (b[2] - b[0]) * sx > 0.5) pen.fill(path, "evenodd");
  }
  pen.setTransform(ratio, 0, 0, ratio, 0, 0);

  // Degrees that are downloaded: their relief when close, a tint when not
  for (const [lat, lon] of state.cells) {
    if (lat > top || lat + 1 < bottom || lon > right || lon + 1 < left) continue;
    const place = box([lat + 1, lon, lat, lon + 1]);
    const relief = view.scale > 40 && picture(`/relief/${lat}_${lon}.png`);
    if (relief) pen.drawImage(relief, ...place);
    else { pen.fillStyle = "#6d8f5f66"; pen.fillRect(...place); }
  }

  // The grid of degrees: each square is a Copernicus file
  const step = view.scale > 9 ? 1 : 10;
  pen.lineWidth = 1;
  pen.strokeStyle = view.scale > 40 ? "#1d2b3655" : "#1d2b3626";
  pen.beginPath();
  for (let lon = Math.max(Math.ceil(left / step) * step, -180); lon <= Math.min(right, 180); lon += step) {
    const x = Math.round(toScreen(0, lon)[0]) + 0.5;
    pen.moveTo(x, toScreen(Math.min(top, 90), 0)[1]); pen.lineTo(x, toScreen(Math.max(bottom, -90), 0)[1]);
  }
  for (let lat = Math.max(Math.ceil(bottom / step) * step, -90); lat <= Math.min(top, 90); lat += step) {
    const y = Math.round(toScreen(lat, 0)[1]) + 0.5;
    pen.moveTo(toScreen(0, Math.max(left, -180))[0], y); pen.lineTo(toScreen(0, Math.min(right, 180))[0], y);
  }
  pen.stroke();
  if (view.scale > 90) {
    pen.font = "11px system-ui, sans-serif";
    for (let lat = Math.max(Math.floor(bottom), -90); lat < Math.min(top, 90); lat++)
      for (let lon = Math.max(Math.floor(left), -180); lon < Math.min(right, 180); lon++) {
        const [x, y] = toScreen(lat, lon);
        write(cellName(lat, lon), x + 5, y - 6);
      }
  }

  for (const region of state.regions) {
    const place = box(region.outline);
    const land = region.built && place[2] > 60 && picture(`/preview/${region.name}.png?${region.built}`);
    if (land) pen.drawImage(land, ...place);
    frame(place, region.file === picked ? 3 : 1.5);
    if (view.scale > 20) { pen.font = "600 12px system-ui, sans-serif"; write(region.title, place[0], place[1] - 6); }
  }
  if (chosen) {
    const place = box(outline(chosen));
    pen.fillStyle = COLOURS.region + "33";
    pen.fillRect(...place);
    if (place[2] / chosen.cols > 7) {
      pen.strokeStyle = COLOURS.region + "66";
      pen.lineWidth = 1;
      pen.beginPath();
      for (let i = 1; i < chosen.cols; i++) { const x = place[0] + place[2] * i / chosen.cols; pen.moveTo(x, place[1]); pen.lineTo(x, place[1] + place[3]); }
      for (let i = 1; i < chosen.rows; i++) { const y = place[1] + place[3] * i / chosen.rows; pen.moveTo(place[0], y); pen.lineTo(place[0] + place[2], y); }
      pen.stroke();
    }
    frame(place, 3);
  }
  paintPlaces(top, left, bottom, right);
}
function frame(place, thick) {
  pen.strokeStyle = COLOURS.region;
  pen.lineWidth = thick;
  if (place[2] < 6) { pen.beginPath(); pen.arc(place[0] + place[2] / 2, place[1] + place[3] / 2, 4, 0, 7); pen.stroke(); }
  else pen.strokeRect(...place);
}
function write(text, x, y) {
  pen.strokeStyle = "#fffc"; pen.lineWidth = 3; pen.lineJoin = "round"; pen.strokeText(text, x, y);
  pen.fillStyle = COLOURS.ink; pen.fillText(text, x, y);
}
function paintPlaces(top, left, bottom, right) {
  const rank = Math.log2(view.scale) * 1.5 - 4, taken = [];
  pen.font = "12px system-ui, sans-serif";
  for (const [name, , lat, lon, important] of world.places) {
    if (important > rank) break;
    if (lat > top || lat < bottom || lon < left || lon > right) continue;
    const [x, y] = toScreen(lat, lon), w = pen.measureText(name).width + 10;
    if (taken.some(t => x < t[0] + t[2] && x + w > t[0] && Math.abs(y - t[1]) < 15)) continue;
    taken.push([x, y, w]);
    pen.beginPath(); pen.arc(x, y, 2.5, 0, 7); pen.fillStyle = COLOURS.ink; pen.fill();
    write(name, x + 6, y + 4);
  }
}

const cellName = (lat, lon) => `${lat < 0 ? "S" : "N"}${String(Math.abs(lat)).padStart(2, "0")} ${lon < 0 ? "W" : "E"}${String(Math.abs(lon)).padStart(3, "0")}`;

// ---- Choosing ----

function clampChoice() {
  chosen.rows = Math.min(Math.max(Math.round(chosen.rows) || 1, 1), state.largest);
  chosen.cols = Math.min(Math.max(Math.round(chosen.cols) || 1, 1), state.largest);
}
function choose(from, to) {
  const north = Math.max(from[0], to[0]), west = Math.min(from[1], to[1]);
  const [n, e] = perDegree((from[0] + to[0]) / 2);
  chosen = { north, west, rows: Math.abs(from[0] - to[0]) * n / TILE, cols: Math.abs(from[1] - to[1]) * e / TILE };
  clampChoice();
  // It grows from where the drag began
  const now = outline(chosen);
  if (from[0] < to[0]) chosen.north = from[0] + now[0] - now[2];
  if (from[1] > to[1]) chosen.west = from[1] - now[3] + now[1];
  pick(null, false);
  tell();
}
function tell(fields = true) {
  $("form").hidden = !chosen;
  $("hint").hidden = !!chosen;
  if (chosen) {
    if (fields) { $("cols").value = chosen.cols; $("rows").value = chosen.rows; }
    $("cols").max = $("rows").max = state.largest;
    const o = outline(chosen), km = n => (n * TILE / 1000).toFixed(1);
    $("size").textContent = `${km(chosen.cols)} × ${km(chosen.rows)} km, about ${Math.ceil(chosen.cols * chosen.rows * 0.08)} MB`;
    const have = new Set(state.cells.map(String));
    $("needs").replaceChildren();
    for (let lat = Math.floor(o[0]); lat >= Math.floor(o[2]); lat--)
      for (let lon = Math.floor(o[1]); lon <= Math.floor(o[3]); lon++) {
        const item = document.createElement("li"), note = document.createElement("span");
        item.textContent = cellName(lat, lon);
        note.textContent = have.has(String([lat, lon])) ? "downloaded" : "to download";
        note.className = "soft";
        item.append(note);
        $("needs").append(item);
      }
  }
  $("build").disabled = state.job.busy;
  draw();
}
function setChoosing(on) {
  choosing = on;
  $("choose").classList.toggle("on", on);
  $("choose").setAttribute("aria-pressed", on);
  canvas.classList.toggle("choosing", on);
}
const inside = ([lat, lon]) => {
  if (!chosen) return false;
  const o = outline(chosen);
  return lat < o[0] && lat > o[2] && lon > o[1] && lon < o[3];
};

canvas.addEventListener("pointerdown", event => {
  if (event.button) return;
  canvas.setPointerCapture(event.pointerId);
  const at = toMap(event.offsetX, event.offsetY);
  if (choosing || event.shiftKey) drag = { kind: "choose", from: at };
  else if (inside(at)) drag = { kind: "move", at, north: chosen.north, west: chosen.west };
  else drag = { kind: "pan", x: event.offsetX, y: event.offsetY, moved: false };
  if (drag.kind === "pan") canvas.classList.add("moving");
});
canvas.addEventListener("pointermove", event => {
  const at = toMap(event.offsetX, event.offsetY);
  $("where").hidden = false;
  $("where").textContent = `${Math.abs(at[0]).toFixed(3)}° ${at[0] < 0 ? "S" : "N"}  ${Math.abs(at[1]).toFixed(3)}° ${at[1] < 0 ? "W" : "E"}`;
  if (!drag) return canvas.classList.toggle("over", !choosing && inside(at));
  if (drag.kind === "choose") choose(drag.from, at);
  else if (drag.kind === "move") {
    chosen.north = drag.north + at[0] - drag.at[0];
    chosen.west = drag.west + at[1] - drag.at[1];
    tell();
  } else {
    const dx = event.offsetX - drag.x, dy = event.offsetY - drag.y;
    if (Math.abs(dx) + Math.abs(dy) > 3) drag.moved = true;
    if (!drag.moved) return;
    view.lon -= dx / view.scale / narrow();
    view.lat += dy / view.scale;
    drag.x = event.offsetX; drag.y = event.offsetY;
    keepInside();
    draw();
  }
});
const letGo = event => {
  if (drag?.kind === "choose") { setChoosing(false); if (chosen && !$("name").value) $("name").focus(); }
  if (drag?.kind === "pan" && !drag.moved && event.type === "pointerup") {
    const [lat, lon] = toMap(event.offsetX, event.offsetY);
    const hit = state.regions.find(({ outline: o }) => lat < o[0] && lat > o[2] && lon > o[1] && lon < o[3]);
    pick(hit?.file ?? null, false);
  }
  drag = null;
  canvas.classList.remove("moving");
};
canvas.addEventListener("pointerup", letGo);
canvas.addEventListener("pointercancel", letGo);
canvas.addEventListener("wheel", event => {
  event.preventDefault();
  zoom(Math.exp(-event.deltaY * (event.deltaMode ? 0.05 : 0.0015)), event.offsetX, event.offsetY);
}, { passive: false });
$("in").onclick = () => zoom(2);
$("out").onclick = () => zoom(0.5);
$("choose").onclick = () => setChoosing(!choosing);
addEventListener("keydown", event => { if (event.key === "Escape") { setChoosing(false); chosen = null; tell(); } });
for (const id of ["cols", "rows"]) $(id).addEventListener("input", () => {
  if (!chosen || !$(id).value) return;
  chosen[id] = +$(id).value;
  clampChoice();
  tell(false);
});
for (const id of ["cols", "rows"]) $(id).addEventListener("change", () => tell());

// ---- Old regions, and the work ----

function pick(file, go = true) {
  picked = file;
  const region = state.regions.find(r => r.file === file);
  $("again").hidden = !region;
  $("reveal").hidden = !region?.built;
  if (region) {
    $("again").textContent = `${region.built ? "Rebuild" : "Build"} ${region.title}`;
    if (go) show(region.outline);
  }
  draw();
}
async function ask(wish, address = "/api/build") {
  const answer = await fetch(address, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(wish) });
  const body = await answer.json();
  if (!answer.ok) throw new Error(body.error);
  return body.region;
}
async function begin(wish, done) {
  $("error").textContent = "";
  try { const file = await ask(wish); done?.(file); }
  catch (problem) { $("work").hidden = false; $("error").textContent = problem.message; return; }
  refresh();
}
$("form").onsubmit = event => {
  event.preventDefault();
  const name = $("name").value;
  begin({ name, ...chosen }, file => { chosen = null; $("name").value = ""; picked = file; tell(); });
};
$("again").onclick = () => begin({ region: picked });
$("reveal").onclick = async () => {
  try { await ask({ region: picked }, "/api/reveal"); }
  catch (problem) { $("work").hidden = false; $("error").textContent = problem.message; }
};

let timer = null;
async function refresh() {
  clearTimeout(timer);
  try {
    state = await (await fetch("/api/state")).json();
  } catch {
    $("work").hidden = false;
    $("error").textContent = "Landfall has stopped. Close it and open it again.";
    timer = setTimeout(refresh, 3000);
    return;
  }
  const { job } = state;
  if (job.region) {
    $("work").hidden = false;
    $("workname").textContent = job.busy ? `Building ${job.region}` : job.error ? `${job.region} was not built` : `${job.region} is ready`;
    $("log").replaceChildren(...job.lines.map(line => Object.assign(document.createElement("li"), { textContent: line })));
    $("error").textContent = job.error ?? "";
    $("progress").hidden = !job.busy;
    if (job.progress?.[2]) { $("progress").max = job.progress[2]; $("progress").value = job.progress[1]; }
    else $("progress").removeAttribute("value");
    $("howfar").textContent = job.busy ? job.progress?.[0] ?? "" : "";
  }
  $("regions").replaceChildren(...state.regions.map(region => {
    const item = document.createElement("li"), button = document.createElement("button");
    button.textContent = `${region.title}, ${region.cols} × ${region.rows} tiles${region.built ? "" : " (not built)"}`;
    button.onclick = () => pick(region.file);
    item.append(button);
    return item;
  }));
  $("again").disabled = job.busy;
  pick(picked, false);
  tell(false);
  if (job.busy) timer = setTimeout(refresh, 500);
}

// ---- Search ----

const plain = text => text.normalize("NFD").replace(/[\u0300-\u036f’'.]/g, "").toLowerCase();
$("search").addEventListener("input", () => {
  const wanted = plain($("search").value.trim());
  const found = wanted.length < 2 || !world ? [] : world.places.filter(p => plain(p[0]).startsWith(wanted)).slice(0, 8);
  $("found").hidden = !found.length;
  $("found").replaceChildren(...found.map(([name, country, lat, lon]) => {
    const item = document.createElement("li"), button = document.createElement("button");
    button.textContent = `${name}, ${country}`;
    button.onclick = () => {
      $("found").hidden = true;
      $("search").value = "";
      show([lat + 0.4, lon - 0.5, lat - 0.4, lon + 0.5], 1);
    };
    item.append(button);
    return item;
  }));
});
$("search").addEventListener("keydown", event => {
  if (event.key === "Enter") $("found").querySelector("button")?.click();
  if (event.key === "Escape") $("found").hidden = true;
});

new ResizeObserver(() => { keepInside(); paint(); }).observe(canvas);
fetch("/assets/world.json").then(answer => answer.json()).then(data => {
  world = { land: prepare(data.land, data.steps), lakes: prepare(data.lakes, data.steps), places: data.places };
  view.scale = 0;
  keepInside();
  draw();
});
refresh();
