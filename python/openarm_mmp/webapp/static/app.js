"use strict";
const el = id => document.getElementById(id);
const dialog = document.querySelector("dialog");
const cameras = [
  ["overview", "Overview", 0, 0, 640, 480],
  ["waist_cam", "Waist", 640, 0, 320, 240],
  ["chest_cam", "Chest", 960, 0, 320, 240],
  ["left_wrist_cam", "Left wrist", 640, 240, 320, 240],
  ["right_wrist_cam", "Right wrist", 960, 240, 320, 240],
];
let focusCamera, playing = false, recording = false, previous = 0;
let backend = "pose";
const views = new Map();
for (const [key, label, , , width, height] of cameras) {
  const button = document.createElement("button");
  button.className = "view";
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const title = document.createElement("span");
  title.textContent = label;
  button.append(canvas, title);
  el("feeds").append(button);
  views.set(key, canvas);
  button.onclick = () => {
    focusCamera = key;
    el("name").textContent = label + " · " + width + " × " + height;
    el("detail").width = width;
    el("detail").height = height;
    inspect();
    dialog.showModal();
  };
}
function inspect() {
  el("detail").getContext("2d").drawImage(views.get(focusCamera), 0, 0);
}
function play(active) {
  playing = active;
  el("play").textContent = active ? "Pause" : "Play";
  el("step").disabled = active;
  if (!active) el("rate").textContent = "Paused";
}
function save(blob, name) {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 60000);
}
async function request(url, data) {
  const res = await fetch(url, data ? {
    method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(data)
  } : {});
  if (!res.ok) throw Error(await res.text());
  return res;
}
// Serialize commands with frame reads. A slow simulation never queues live ticks.
let pending = Promise.resolve();
function enqueue(fn) {
  pending = pending.then(fn).catch(error => {
    play(false);
    el("backend").value = backend;
    el("error").textContent = error.message;
  });
  return pending;
}
async function frame(url, data) {
  const res = await request(url, data);
  el("error").textContent = "";
  backend = res.headers.get("X-Backend");
  el("backend").value = backend;
  el("placement").hidden = backend !== "pose";
  recording = res.headers.get("X-Recording") === "1";
  el("record").classList.toggle("recording", recording);
  el("record").querySelector("span").textContent = recording ? "Stop & save" : "Record MP4";
  el("tick").textContent = (Number(res.headers.get("X-Tick")) / 30).toFixed(2) + " s";
  const bitmap = await createImageBitmap(await res.blob());
  for (const [key, , x, y, w, h] of cameras) {
    views.get(key).getContext("2d").drawImage(bitmap, x, y, w, h, 0, 0, w, h);
  }
  bitmap.close();
  if (dialog.open) inspect();
  if (playing) {
    const now = performance.now();
    el("rate").textContent = (1000 / (now - previous)).toFixed(1) + " FPS";
    previous = now;
  }
}
const step = () => frame("/step", {arm: +el("arm").value, jaw: +el("jaw").value});
function targets(home = false) {
  if (home) { el("arm").value = 0; el("jaw").value = 50; }
  el("degrees").textContent = el("arm").value + "°";
  el("mm").textContent = el("jaw").value + " mm";
}
let generation = 0;
async function run(token) {
  while (playing && token === generation) {
    const start = performance.now();
    await enqueue(step);
    await new Promise(resolve => setTimeout(resolve, Math.max(0, 1000/30 - performance.now() + start)));
  }
}
el("play").onclick = () => {
  play(!playing);
  previous = performance.now();
  if (playing) run(++generation);
};
el("step").onclick = () => enqueue(step);
el("home").onclick = () => { targets(true); if (!playing) enqueue(step); };
el("arm").oninput = el("jaw").oninput = () => targets();
el("backend").onchange = event => {
  play(false);
  const next = event.target.value;
  el("placement").reset();
  targets(true);
  enqueue(() => frame("/backend", {backend: next}));
};
el("close").onclick = () => dialog.close();
for (const id of ["png", "save"]) {
  el(id).onclick = () => enqueue(async () => {
    const camera = id === "png" ? "all" : focusCamera;
    save(await (await request("/png/" + camera)).blob(), "openarm-" + camera + ".png");
  });
}
el("record").onclick = () => enqueue(async () => {
  if (recording) {
    save(await (await request("/stop", {})).blob(), "openarm.mp4");
    await frame("/frame");
  } else {
    await frame("/record", {});
    if (!playing) el("play").click();
  }
});
enqueue(async () => {
  el("gpu").textContent = (await (await request("/status")).json()).renderer;
  await frame("/frame");
  play(false);
});

el("placement").onsubmit = event => {
  event.preventDefault();
  enqueue(() => frame("/bottle", {x_mm: +el("x").value, y_mm: +el("y").value}));
};
