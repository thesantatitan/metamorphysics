#!/usr/bin/env python3
"""Temporary loopback web UI for interactively exploring configs/reset_bank.npz on popdesk.

Uses WorkcellRenderer (EGL) on the HTTP server thread and FastSim Stage 2 MIT
for optional live physics rollout verification of any selected reset state.
"""

from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import cv2
import numpy as np

from openarm_mmp.fast_sim import MIT, STAGE_2, FastSim
from openarm_mmp.renderer import OVERVIEW, WorkcellRenderer, policy_mosaic
from openarm_mmp.reset_bank import (
    DEFAULT_KD,
    DEFAULT_KP,
    FAMILIES,
    FINGER_HI,
    FINGER_LO,
    HI_L,
    HI_R,
    INIT_SUBSTAGES,
    LEAD,
    LO_L,
    LO_R,
    RELEASE_RAD,
    TABLE_Z,
    UNSCREW_SUBSTAGES,
    ResetBank,
    bottle_tilt_deg,
)
from openarm_mmp.visual_assets import VisualFK, load_asset_bundle
from openarm_mmp.webapp.sim_session import ACTUATORS, mesh_pose

HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>OpenArm Reset Bank Explorer</title>
<style>
  :root {
    --bg: #0f1115;
    --panel: #171a21;
    --panel-2: #1f2430;
    --border: #2b3140;
    --text: #e6eaf2;
    --muted: #939db2;
    --accent: #58a6ff;
    --green: #3fb950;
    --amber: #d29922;
    --red: #f85149;
    --purple: #bc8cff;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; background: var(--bg); color: var(--text);
    font: 13px/1.4 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  }
  header {
    display: flex; align-items: center; justify-content: space-between;
    padding: 10px 16px; border-bottom: 1px solid var(--border); background: var(--panel);
    gap: 12px; flex-wrap: wrap;
  }
  header h1 { font-size: 15px; margin: 0; font-weight: 600; letter-spacing: 0.2px; }
  .tabs { display: flex; gap: 6px; flex-wrap: wrap; }
  button, select, input {
    background: var(--panel-2); color: var(--text); border: 1px solid var(--border);
    border-radius: 6px; padding: 5px 10px; font: inherit; cursor: pointer;
  }
  button:hover { border-color: var(--accent); }
  button.active { background: #1d324d; border-color: var(--accent); color: #fff; }
  button.primary { background: #1f6feb; border-color: #388bfd; color: #fff; font-weight: 500; }
  button.primary:hover { background: #388bfd; }
  .layout {
    display: grid; grid-template-columns: minmax(0, 1.55fr) minmax(340px, 440px);
    gap: 12px; padding: 12px; max-width: 1760px; margin: 0 auto;
  }
  @media (max-width: 1100px) { .layout { grid-template-columns: 1fr; } }
  .card {
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px;
    padding: 12px; display: flex; flex-direction: column; gap: 10px;
  }
  .viewer-wrap {
    position: relative; background: #000; border-radius: 8px; overflow: hidden;
    border: 1px solid var(--border); min-height: 360px; display: flex; align-items: center; justify-content: center;
  }
  .viewer-wrap img { width: 100%; height: auto; display: block; }
  .cam-bar { display: flex; align-items: center; justify-content: space-between; gap: 8px; flex-wrap: wrap; }
  .nav-bar {
    display: grid; grid-template-columns: auto auto auto 1fr auto auto; gap: 8px; align-items: center;
  }
  .nav-bar input[type=range] { width: 100%; padding: 0; accent-color: var(--accent); }
  .nav-bar input[type=number] { width: 78px; text-align: right; }
  .filters { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; }
  .filters label { color: var(--muted); font-size: 12px; display: flex; align-items: center; gap: 5px; }
  .badges { display: flex; gap: 6px; flex-wrap: wrap; }
  .badge {
    font-size: 11px; padding: 2px 7px; border-radius: 999px; font-weight: 500;
    border: 1px solid var(--border); background: var(--panel-2);
  }
  .badge.ok { border-color: #2ea043; background: #132d1c; color: #7ee787; }
  .badge.warn { border-color: #9e6a03; background: #2c210b; color: #f2cc60; }
  .badge.fam0 { border-color: #58a6ff; background: #14263d; color: #79c0ff; }
  .badge.fam1 { border-color: #bc8cff; background: #251a3d; color: #d2a8ff; }
  .badge.fam2 { border-color: #3fb950; background: #132d1c; color: #7ee787; }
  .kv-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 6px 12px; font-size: 12px; }
  .kv { display: flex; justify-content: space-between; gap: 8px; border-bottom: 1px dashed #232836; padding-bottom: 3px; }
  .kv span:first-child { color: var(--muted); }
  .kv span:last-child { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
  .joints-wrap { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }
  .joint-col h3 { margin: 0 0 6px; font-size: 12px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.5px; }
  .jrow { display: grid; grid-template-columns: 32px 1fr 52px; align-items: center; gap: 6px; font-size: 11px; margin-bottom: 3px; }
  .jrow .jval { text-align: right; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
  .jbar { height: 7px; background: #252b38; border-radius: 4px; position: relative; overflow: hidden; }
  .jbar .jfill { position: absolute; top: 0; bottom: 0; width: 6px; margin-left: -3px; border-radius: 3px; background: var(--accent); }
  .scatter-box { position: relative; }
  canvas#scatter {
    width: 100%; height: 220px; background: #11141b; border: 1px solid var(--border);
    border-radius: 8px; cursor: crosshair; display: block;
  }
  .rollout-bar {
    display: flex; align-items: center; gap: 8px; flex-wrap: wrap;
    padding: 8px 10px; background: #131720; border: 1px solid var(--border); border-radius: 8px;
  }
  .rollout-bar .status { font-size: 12px; color: var(--muted); font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
  .kbd { font-size: 11px; color: var(--muted); }
</style>
</head>
<body>
<header>
  <div style="display:flex;align-items:center;gap:12px;flex-wrap:wrap">
    <h1>OpenArm Reset Bank Explorer</h1>
    <div class="tabs" id="familyTabs"></div>
  </div>
  <div class="kbd">Keys: ← / → prev/next · R random · Space autoplay · P physics rollout</div>
</header>

<div class="layout">
  <!-- Left: Live EGL render + controls -->
  <div class="card">
    <div class="cam-bar">
      <div class="tabs" id="camTabs"></div>
      <div class="filters">
        <label>Substage
          <select id="substageSel"></select>
        </label>
        <label>Sort
          <select id="sortSel">
            <option value="index">Bank Index</option>
            <option value="progress">Unscrew u</option>
            <option value="tilt">Bottle Tilt</option>
            <option value="s_right">Traj s_R</option>
            <option value="s_left">Traj s_L</option>
            <option value="bx">Bottle X</option>
            <option value="by">Bottle Y</option>
            <option value="bz">Bottle Z</option>
            <option value="pen">Max Pen</option>
            <option value="force">Peak Force</option>
          </select>
        </label>
      </div>
    </div>

    <div class="viewer-wrap">
      <img id="frame" alt="Rendered OpenArm reset state" />
    </div>

    <div class="nav-bar">
      <button id="prevBtn">← Prev</button>
      <button id="nextBtn">Next →</button>
      <button id="randBtn">Random</button>
      <input id="slider" type="range" min="0" max="0" value="0" />
      <input id="posInput" type="number" min="0" value="0" title="Position in current filtered view" />
      <button id="playBtn">Play</button>
    </div>

    <div class="rollout-bar">
      <button class="primary" id="rolloutBtn">Rollout +100ms (FastSim Stage 2)</button>
      <button id="resetRolloutBtn" disabled>Reset t=0</button>
      <input id="rolloutSlider" type="range" min="0" max="0" value="0" style="flex:1;min-width:120px" disabled />
      <span class="status" id="rolloutStatus">Static reset state (t = 0 ms)</span>
    </div>
  </div>

  <!-- Right: State inspector + clickable distribution scatter -->
  <div class="card">
    <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap">
      <strong id="stateTitle">State #0</strong>
      <div class="badges" id="badges"></div>
    </div>

    <div class="kv-grid" id="kvGrid"></div>

    <div class="joints-wrap">
      <div class="joint-col">
        <h3>Left Arm &amp; Jaw</h3>
        <div id="leftJoints"></div>
      </div>
      <div class="joint-col">
        <h3>Right Arm &amp; Jaw</h3>
        <div id="rightJoints"></div>
      </div>
    </div>

    <div class="scatter-box">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px">
        <span style="color:var(--muted);font-size:12px">Click any point to inspect</span>
        <select id="plotMode">
          <option value="xy">Bottle X vs Y (Table Top)</option>
          <option value="xz">Bottle X vs Z (Side)</option>
          <option value="traj">Transport s_R vs s_L</option>
          <option value="unscrew">Unscrew u vs Tilt°</option>
        </select>
      </div>
      <canvas id="scatter" width="420" height="220"></canvas>
    </div>
  </div>
</div>

<script>
const CAMS = [
  ["all", "Overview + 4 Cams"],
  ["overview", "Overview"],
  ["waist_cam", "Waist"],
  ["chest_cam", "Chest"],
  ["left_wrist_cam", "Left Wrist"],
  ["right_wrist_cam", "Right Wrist"],
];
const FAM_NAMES = ["init", "grasped", "unscrew-progress"];
const FAM_COLORS = ["#58a6ff", "#bc8cff", "#3fb950"];

let INDEX = null;
let filtered = [];
let cursor = 0;
let currentFamily = "all";
let currentSubstage = "all";
let currentCam = "all";
let playing = false;
let playTimer = null;
let rolloutFrames = null; // [{t_ms, forces, pen_mm, tilt_deg, angle_rad}]
let rolloutIdx = 0;
let renderSeq = 0;

async function fetchJSON(url, opts) {
  const r = await fetch(url, opts);
  if (!r.ok) throw new Error(await r.text());
  return r.json();
}

function buildTabs() {
  const fwrap = document.getElementById("familyTabs");
  const counts = { all: INDEX.count, init: 0, grasped: 0, "unscrew-progress": 0 };
  for (const f of INDEX.family_id) counts[FAM_NAMES[f]]++;
  for (const key of ["all", ...FAM_NAMES]) {
    const b = document.createElement("button");
    b.textContent = `${key} (${counts[key]})`;
    b.dataset.fam = key;
    if (key === currentFamily) b.classList.add("active");
    b.onclick = () => {
      currentFamily = key;
      currentSubstage = "all";
      updateSubstageOptions();
      document.querySelectorAll("#familyTabs button").forEach(x => x.classList.toggle("active", x.dataset.fam === key));
      // Helpful default plot mode per family
      const pm = document.getElementById("plotMode");
      if (key === "init") pm.value = "xy";
      else if (key === "grasped") pm.value = "traj";
      else if (key === "unscrew-progress") pm.value = "unscrew";
      applyFilter(true);
    };
    fwrap.appendChild(b);
  }
  const cwrap = document.getElementById("camTabs");
  for (const [k, label] of CAMS) {
    const b = document.createElement("button");
    b.textContent = label;
    b.dataset.cam = k;
    if (k === currentCam) b.classList.add("active");
    b.onclick = () => {
      currentCam = k;
      document.querySelectorAll("#camTabs button").forEach(x => x.classList.toggle("active", x.dataset.cam === k));
      renderCurrent();
    };
    cwrap.appendChild(b);
  }
  updateSubstageOptions();
}

function updateSubstageOptions() {
  const sel = document.getElementById("substageSel");
  sel.innerHTML = "";
  const opts = [["all", "All"]];
  if (currentFamily === "init") {
    opts.push(["0", "pre_grasp_approach"], ["1", "enveloping_closing"], ["2", "table_grasped"]);
  } else if (currentFamily === "unscrew-progress") {
    opts.push(["0", "left_near_cap_open"], ["1", "left_holding_cap"]);
  } else if (currentFamily === "grasped") {
    opts.push(["0", "transport"]);
  }
  for (const [v, l] of opts) {
    const o = document.createElement("option");
    o.value = v; o.textContent = l;
    sel.appendChild(o);
  }
  sel.value = currentSubstage;
}

function applyFilter(resetCursor = false) {
  const famId = currentFamily === "all" ? -1 : FAM_NAMES.indexOf(currentFamily);
  const subId = currentSubstage === "all" ? -1 : Number(currentSubstage);
  const list = [];
  for (let i = 0; i < INDEX.count; i++) {
    if (famId >= 0 && INDEX.family_id[i] !== famId) continue;
    if (subId >= 0 && INDEX.substage_id[i] !== subId) continue;
    list.push(i);
  }
  const sortBy = document.getElementById("sortSel").value;
  const val = (i) => {
    switch (sortBy) {
      case "progress": return INDEX.progress[i];
      case "tilt": return INDEX.tilt[i];
      case "s_right": return INDEX.s_right[i] ?? -1;
      case "s_left": return INDEX.s_left[i] ?? -1;
      case "bx": return INDEX.bx[i];
      case "by": return INDEX.by[i];
      case "bz": return INDEX.bz[i];
      case "pen": return INDEX.pen_mm[i];
      case "force": return INDEX.force_n[i];
      default: return i;
    }
  };
  list.sort((a, b) => val(a) - val(b));
  filtered = list;
  if (resetCursor) cursor = 0;
  cursor = Math.max(0, Math.min(cursor, Math.max(0, filtered.length - 1)));
  const slider = document.getElementById("slider");
  slider.max = Math.max(0, filtered.length - 1);
  slider.value = cursor;
  document.getElementById("posInput").max = Math.max(0, filtered.length - 1);
  document.getElementById("posInput").value = cursor;
  clearRollout();
  showSelected();
}

function clearRollout() {
  rolloutFrames = null;
  rolloutIdx = 0;
  document.getElementById("resetRolloutBtn").disabled = true;
  const rs = document.getElementById("rolloutSlider");
  rs.disabled = true; rs.max = 0; rs.value = 0;
  document.getElementById("rolloutStatus").textContent = "Static reset state (t = 0 ms)";
}

async function showSelected() {
  if (!filtered.length) return;
  const bankIdx = filtered[cursor];
  document.getElementById("slider").value = cursor;
  document.getElementById("posInput").value = cursor;
  drawScatter();
  renderCurrent();
  const detail = await fetchJSON(`/api/state/${bankIdx}`);
  renderInspector(detail);
}

function renderCurrent() {
  if (!filtered.length) return;
  const bankIdx = filtered[cursor];
  const seq = ++renderSeq;
  const url = rolloutFrames
    ? `/api/rollout_frame/${rolloutIdx}?cam=${encodeURIComponent(currentCam)}&seq=${seq}`
    : `/api/render/${bankIdx}?cam=${encodeURIComponent(currentCam)}&seq=${seq}`;
  document.getElementById("frame").src = url;
}

function renderInspector(d) {
  document.getElementById("stateTitle").textContent =
    `Bank #${d.index}  (${cursor + 1} / ${filtered.length})`;

  const badges = document.getElementById("badges");
  badges.innerHTML = "";
  const addBadge = (txt, cls) => {
    const s = document.createElement("span");
    s.className = "badge " + cls; s.textContent = txt; badges.appendChild(s);
  };
  addBadge(d.family, "fam" + d.family_id);
  addBadge(d.substage, "");
  addBadge(d.right_holding ? "R: holding" : "R: free", d.right_holding ? "ok" : "");
  addBadge(d.left_holding ? "L: holding" : "L: free", d.left_holding ? "ok" : "");

  const bp = d.bottle_position.map(v => (v * 1000).toFixed(1));
  const bq = d.bottle_orientation.map(v => v.toFixed(3));
  const kvs = [
    ["bottle_pos (mm)", `[${bp.join(", ")}]`],
    ["bottle_tilt", `${d.bottle_tilt_deg.toFixed(2)}°`],
    ["bottle_quat", `[${bq.join(", ")}]`],
    ["cap_unscrew u", `${d.cap_unscrew_progress.toFixed(4)} (${(d.cap_unscrew_progress * 3).toFixed(2)} turns)`],
    ["axial_lift", `${(d.cap_unscrew_progress * 12).toFixed(2)} mm`],
    ["traj (s_R, s_L)", `${d.traj_s_right === null ? "—" : d.traj_s_right.toFixed(3)}, ${d.traj_s_left.toFixed(3)}`],
    ["verify max pen", `${d.verify_penetration_mm.toFixed(4)} mm`],
    ["verify peak F", `${d.verify_peak_force_n.toFixed(2)} N`],
    ["verify max tilt", `${d.verify_tilt_deg.toFixed(2)}°`],
    ["loaded (R / L)", `${d.verify_right_loaded ? "YES" : "no"} / ${d.verify_left_loaded ? "YES" : "no"}`],
  ];
  const grid = document.getElementById("kvGrid");
  grid.innerHTML = kvs.map(([k, v]) => `<div class="kv"><span>${k}</span><span>${v}</span></div>`).join("");

  const renderJointCol = (elId, vals, lo, hi, prefix) => {
    const el = document.getElementById(elId);
    el.innerHTML = vals.map((v, j) => {
      const pct = Math.max(0, Math.min(100, ((v - lo[j]) / (hi[j] - lo[j])) * 100));
      const isJaw = j === 7;
      const lbl = isJaw ? "Jaw" : `${prefix}${j + 1}`;
      const txt = isJaw ? `${(v * 1000).toFixed(1)}m` : v.toFixed(2);
      const col = (pct < 4 || pct > 96) ? "var(--amber)" : "var(--accent)";
      return `<div class="jrow"><span>${lbl}</span><div class="jbar"><div class="jfill" style="left:${pct}%;background:${col}"></div></div><span class="jval">${txt}</span></div>`;
    }).join("");
  };
  renderJointCol("leftJoints", d.arm_joint_and_gripper_positions.slice(0, 8), d.lo_l, d.hi_l, "L");
  renderJointCol("rightJoints", d.arm_joint_and_gripper_positions.slice(8, 16), d.lo_r, d.hi_r, "R");
}

function scatterCoords(mode) {
  const xs = [], ys = [];
  let xLabel = "", yLabel = "";
  for (const i of filtered) {
    if (mode === "xy") {
      xs.push(INDEX.bx[i] * 1000); ys.push(INDEX.by[i] * 1000);
      xLabel = "Bottle X (mm)"; yLabel = "Bottle Y (mm)";
    } else if (mode === "xz") {
      xs.push(INDEX.bx[i] * 1000); ys.push(INDEX.bz[i] * 1000);
      xLabel = "Bottle X (mm)"; yLabel = "Bottle Z (mm)";
    } else if (mode === "traj") {
      xs.push(INDEX.s_right[i] === null ? -0.05 : INDEX.s_right[i]);
      ys.push(INDEX.s_left[i]);
      xLabel = "Right Traj s_R"; yLabel = "Left Traj s_L";
    } else {
      xs.push(INDEX.progress[i]); ys.push(INDEX.tilt[i]);
      xLabel = "Cap Unscrew u"; yLabel = "Bottle Tilt (°)";
    }
  }
  return { xs, ys, xLabel, yLabel };
}

let lastPlotTransform = null;
function drawScatter() {
  const canvas = document.getElementById("scatter");
  const ctx = canvas.getContext("2d");
  const W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);
  if (!filtered.length) return;

  const mode = document.getElementById("plotMode").value;
  const { xs, ys, xLabel, yLabel } = scatterCoords(mode);
  let xmin = Math.min(...xs), xmax = Math.max(...xs);
  let ymin = Math.min(...ys), ymax = Math.max(...ys);
  if (xmax - xmin < 1e-6) { xmin -= 1; xmax += 1; }
  if (ymax - ymin < 1e-6) { ymin -= 1; ymax += 1; }
  const padL = 42, padR = 12, padT = 12, padB = 26;
  const sx = (x) => padL + ((x - xmin) / (xmax - xmin)) * (W - padL - padR);
  const sy = (y) => H - padB - ((y - ymin) / (ymax - ymin)) * (H - padT - padB);
  lastPlotTransform = { xs, ys, sx, sy };

  // Axes
  ctx.strokeStyle = "#2b3140"; ctx.lineWidth = 1;
  ctx.strokeRect(padL, padT, W - padL - padR, H - padT - padB);
  ctx.fillStyle = "#939db2"; ctx.font = "10px monospace";
  ctx.fillText(xmin.toFixed(mode === "xy" || mode === "xz" ? 0 : 2), padL, H - 12);
  ctx.fillText(xmax.toFixed(mode === "xy" || mode === "xz" ? 0 : 2), W - padR - 28, H - 12);
  ctx.fillText(ymax.toFixed(mode === "xy" || mode === "xz" ? 0 : 2), 4, padT + 8);
  ctx.fillText(ymin.toFixed(mode === "xy" || mode === "xz" ? 0 : 2), 4, H - padB);
  ctx.fillText(`${xLabel}  vs  ${yLabel}`, padL + 70, H - 3);

  // Points
  for (let k = 0; k < filtered.length; k++) {
    const i = filtered[k];
    ctx.fillStyle = FAM_COLORS[INDEX.family_id[i]] + "99";
    ctx.beginPath();
    ctx.arc(sx(xs[k]), sy(ys[k]), 2.4, 0, Math.PI * 2);
    ctx.fill();
  }

  // Selected crosshair
  const cx = sx(xs[cursor]), cy = sy(ys[cursor]);
  ctx.strokeStyle = "#ffffff"; ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.arc(cx, cy, 6, 0, Math.PI * 2);
  ctx.moveTo(cx - 10, cy); ctx.lineTo(cx + 10, cy);
  ctx.moveTo(cx, cy - 10); ctx.lineTo(cx, cy + 10);
  ctx.stroke();
}

async function runRollout() {
  if (!filtered.length) return;
  const bankIdx = filtered[cursor];
  const btn = document.getElementById("rolloutBtn");
  btn.disabled = true;
  document.getElementById("rolloutStatus").textContent = "Running FastSim Stage 2 MIT (100 ms)...";
  try {
    const res = await fetchJSON(`/api/rollout/${bankIdx}`, { method: "POST" });
    rolloutFrames = res.frames;
    rolloutIdx = 0;
    const rs = document.getElementById("rolloutSlider");
    rs.disabled = false; rs.max = rolloutFrames.length - 1; rs.value = 0;
    document.getElementById("resetRolloutBtn").disabled = false;
    // Animate smoothly through rollout frames
    for (let k = 0; k < rolloutFrames.length; k++) {
      if (!rolloutFrames) break;
      rolloutIdx = k;
      rs.value = k;
      updateRolloutStatus();
      renderCurrent();
      await new Promise(r => setTimeout(r, 85));
    }
  } finally {
    btn.disabled = false;
  }
}

function updateRolloutStatus() {
  if (!rolloutFrames) return;
  const f = rolloutFrames[rolloutIdx];
  document.getElementById("rolloutStatus").textContent =
    `t=${f.t_ms}ms | tilt=${f.tilt_deg.toFixed(2)}° | pen=${f.pen_mm.toFixed(3)}mm | ` +
    `R_glass=[${f.r_glass[0].toFixed(1)},${f.r_glass[1].toFixed(1)}]N | L_cap=[${f.l_cap[0].toFixed(1)},${f.l_cap[1].toFixed(1)}]N`;
}

function stepCursor(delta) {
  if (!filtered.length) return;
  clearRollout();
  cursor = (cursor + delta + filtered.length) % filtered.length;
  showSelected();
}

function togglePlay() {
  playing = !playing;
  document.getElementById("playBtn").textContent = playing ? "Pause" : "Play";
  if (playing) {
    playTimer = setInterval(() => stepCursor(1), 260);
  } else if (playTimer) {
    clearInterval(playTimer); playTimer = null;
  }
}

async function init() {
  INDEX = await fetchJSON("/api/index");
  buildTabs();
  applyFilter(true);

  document.getElementById("substageSel").onchange = (e) => { currentSubstage = e.target.value; applyFilter(true); };
  document.getElementById("sortSel").onchange = () => applyFilter(true);
  document.getElementById("plotMode").onchange = () => drawScatter();
  document.getElementById("prevBtn").onclick = () => stepCursor(-1);
  document.getElementById("nextBtn").onclick = () => stepCursor(1);
  document.getElementById("randBtn").onclick = () => {
    if (!filtered.length) return;
    clearRollout();
    cursor = Math.floor(Math.random() * filtered.length);
    showSelected();
  };
  document.getElementById("playBtn").onclick = togglePlay;
  document.getElementById("slider").oninput = (e) => { clearRollout(); cursor = Number(e.target.value); showSelected(); };
  document.getElementById("posInput").onchange = (e) => {
    clearRollout();
    cursor = Math.max(0, Math.min(filtered.length - 1, Number(e.target.value) || 0));
    showSelected();
  };
  document.getElementById("rolloutBtn").onclick = runRollout;
  document.getElementById("resetRolloutBtn").onclick = () => { clearRollout(); renderCurrent(); };
  document.getElementById("rolloutSlider").oninput = (e) => {
    if (!rolloutFrames) return;
    rolloutIdx = Number(e.target.value);
    updateRolloutStatus();
    renderCurrent();
  };

  document.getElementById("scatter").onclick = (ev) => {
    if (!lastPlotTransform || !filtered.length) return;
    const rect = ev.target.getBoundingClientRect();
    const mx = (ev.clientX - rect.left) * (ev.target.width / rect.width);
    const my = (ev.clientY - rect.top) * (ev.target.height / rect.height);
    let best = 0, bestD = Infinity;
    const { xs, ys, sx, sy } = lastPlotTransform;
    for (let k = 0; k < filtered.length; k++) {
      const d = (sx(xs[k]) - mx) ** 2 + (sy(ys[k]) - my) ** 2;
      if (d < bestD) { bestD = d; best = k; }
    }
    clearRollout();
    cursor = best;
    showSelected();
  };

  window.addEventListener("keydown", (e) => {
    if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT") return;
    if (e.key === "ArrowLeft") { e.preventDefault(); stepCursor(-1); }
    else if (e.key === "ArrowRight") { e.preventDefault(); stepCursor(1); }
    else if (e.key === "r" || e.key === "R") { document.getElementById("randBtn").click(); }
    else if (e.key === " ") { e.preventDefault(); togglePlay(); }
    else if (e.key === "p" || e.key === "P") { document.getElementById("rolloutBtn").click(); }
  });
}
init();
</script>
</body>
</html>
"""


class ExplorerSession:
    def __init__(self, bank_path: Path, lib_path: Path | None = None):
        self.bank = ResetBank.load(bank_path)
        self.bundle = load_asset_bundle()
        self.fk = VisualFK(self.bundle.urdf_path)
        self.rig = WorkcellRenderer(self.bundle)
        self.sim = FastSim(1, dt=0.002, stage=STAGE_2, mode=MIT, lib_path=lib_path)
        self.static = np.eye(4)
        self.static[2, 3] = TABLE_Z - self.bundle.table_top_z_m
        self._last_render_key = None
        self._last_images = None
        self._rollout_states: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        self._rollout_cache: dict[int, dict[str, np.ndarray]] = {}

        # Precompute compact index payload for fast browser filtering & scatter plot
        tilts = bottle_tilt_deg(self.bank.bottle_orientation)
        self.index_payload = json.dumps(
            {
                "count": len(self.bank),
                "family_id": self.bank.family_id.tolist(),
                "substage_id": self.bank.substage_id.tolist(),
                "bx": np.round(self.bank.bottle_position[:, 0], 4).tolist(),
                "by": np.round(self.bank.bottle_position[:, 1], 4).tolist(),
                "bz": np.round(self.bank.bottle_position[:, 2], 4).tolist(),
                "tilt": np.round(tilts, 2).tolist(),
                "progress": np.round(self.bank.cap_unscrew_progress, 4).tolist(),
                "s_right": [
                    None if not np.isfinite(x) else round(float(x), 4) for x in self.bank.traj_s_right
                ],
                "s_left": [round(float(x), 4) for x in self.bank.traj_s_left],
                "pen_mm": np.round(self.bank.verify_penetration_m * 1000.0, 4).tolist(),
                "force_n": np.round(self.bank.verify_peak_force_n, 2).tolist(),
            }
        ).encode()

    def _render_pose(self, q16: np.ndarray, bottle_pose: np.ndarray, cap_pose: np.ndarray) -> dict[str, np.ndarray]:
        poses = dict(
            self.fk(q16),
            static=self.static,
            bottle=mesh_pose(bottle_pose, glass=True),
            cap=mesh_pose(cap_pose),
        )
        return self.rig.render_rgb(poses)

    def _encode_view(self, images: dict[str, np.ndarray], cam: str) -> bytes:
        if cam == "all":
            rgb = np.hstack([images[OVERVIEW], policy_mosaic(images)])
        elif cam in images:
            rgb = images[cam]
        else:
            rgb = images[OVERVIEW]
        ok, data = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        if not ok:
            raise RuntimeError("JPEG encode failed")
        return data.tobytes()

    def render_bank_entry(self, idx: int, cam: str) -> bytes:
        if self._last_render_key != ("bank", idx):
            self._last_images = self._render_pose(
                self.bank.arm_joint_and_gripper_positions[idx],
                self.bank.bottle_pose[idx],
                self.bank.cap_pose[idx],
            )
            self._last_render_key = ("bank", idx)
        return self._encode_view(self._last_images, cam)

    def state_detail(self, idx: int) -> dict:
        b = self.bank
        fid = int(b.family_id[idx])
        sid = int(b.substage_id[idx])
        fam = FAMILIES[fid]
        if fam == "init":
            sub = INIT_SUBSTAGES[sid]
        elif fam == "unscrew-progress":
            sub = UNSCREW_SUBSTAGES[sid]
        else:
            sub = "transport"
        sr = float(b.traj_s_right[idx])
        return {
            "index": idx,
            "family_id": fid,
            "family": fam,
            "substage_id": sid,
            "substage": sub,
            "bottle_position": b.bottle_position[idx].tolist(),
            "bottle_orientation": b.bottle_orientation[idx].tolist(),
            "bottle_tilt_deg": float(bottle_tilt_deg(b.bottle_orientation[idx])),
            "cap_unscrew_progress": float(b.cap_unscrew_progress[idx]),
            "arm_joint_and_gripper_positions": b.arm_joint_and_gripper_positions[idx].tolist(),
            "traj_s_right": None if not np.isfinite(sr) else sr,
            "traj_s_left": float(b.traj_s_left[idx]),
            "left_holding": bool(b.left_holding[idx]),
            "right_holding": bool(b.right_holding[idx]),
            "verify_penetration_mm": float(b.verify_penetration_m[idx] * 1000.0),
            "verify_peak_force_n": float(b.verify_peak_force_n[idx]),
            "verify_tilt_deg": float(b.verify_tilt_deg[idx]),
            "verify_right_loaded": bool(b.verify_right_loaded[idx]),
            "verify_left_loaded": bool(b.verify_left_loaded[idx]),
            "lo_l": [*LO_L.tolist(), FINGER_LO],
            "hi_l": [*HI_L.tolist(), FINGER_HI],
            "lo_r": [*LO_R.tolist(), FINGER_LO],
            "hi_r": [*HI_R.tolist(), FINGER_HI],
        }

    def run_rollout(self, idx: int, total_ticks: int = 50, stride: int = 5) -> dict:
        """Step FastSim Stage 2 MIT for total_ticks*2ms holding the bank's target and cache frames."""
        self.bank.apply_to_fast_sim(self.sim, np.array([idx], dtype=np.int64), kp=DEFAULT_KP, kd=DEFAULT_KD)
        self._rollout_states = [
            (
                self.bank.arm_joint_and_gripper_positions[idx].copy(),
                self.bank.bottle_pose[idx].copy(),
                self.bank.cap_pose[idx].copy(),
            )
        ]
        self._rollout_cache = {}
        frames = [
            {
                "t_ms": 0,
                "tilt_deg": float(bottle_tilt_deg(self.bank.bottle_orientation[idx])),
                "pen_mm": 0.0,
                "r_glass": [0.0, 0.0],
                "l_cap": [0.0, 0.0],
                "angle_rad": float(self.bank.thread[idx, 0]),
            }
        ]
        for step in range(1, total_ticks + 1):
            self.sim.step(steps=1)
            if step % stride == 0:
                st = self.sim.get_state(["q", "bottle_pose", "cap_pose", "forces", "diagnostics", "thread"])
                q16 = st["q"][0][ACTUATORS].copy()
                bp = st["bottle_pose"][0].copy()
                cp = st["cap_pose"][0].copy()
                f = st["forces"][0]
                d = st["diagnostics"][0]
                self._rollout_states.append((q16, bp, cp))
                frames.append(
                    {
                        "t_ms": step * 2,
                        "tilt_deg": float(bottle_tilt_deg(bp[3:7])),
                        "pen_mm": float(d[0] * 1000.0),
                        "r_glass": [float(f[4]), float(f[6])],
                        "l_cap": [float(f[1]), float(f[3])],
                        "angle_rad": float(st["thread"][0, 0]),
                    }
                )
        return {"index": idx, "frames": frames}

    def render_rollout_frame(self, frame_idx: int, cam: str) -> bytes:
        if frame_idx not in self._rollout_cache:
            q16, bp, cp = self._rollout_states[frame_idx]
            self._rollout_cache[frame_idx] = self._render_pose(q16, bp, cp)
        return self._encode_view(self._rollout_cache[frame_idx], cam)

    def close(self) -> None:
        self.sim.close()
        self.rig.close()


class Handler(BaseHTTPRequestHandler):
    timeout = 10

    def log_request(self, *args):
        pass

    def _send(self, content_type: str, payload: bytes, code: int = 200) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self) -> None:
        parsed = urlsplit(self.path)
        p = parsed.path
        qs = parse_qs(parsed.query)
        cam = qs.get("cam", ["all"])[0]
        s: ExplorerSession = self.server.session
        try:
            if p == "/":
                self._send("text/html; charset=utf-8", HTML.encode())
            elif p == "/api/index":
                self._send("application/json", s.index_payload)
            elif p.startswith("/api/state/"):
                idx = int(p.rsplit("/", 1)[1])
                self._send("application/json", json.dumps(s.state_detail(idx)).encode())
            elif p.startswith("/api/render/"):
                idx = int(p.rsplit("/", 1)[1])
                self._send("image/jpeg", s.render_bank_entry(idx, cam))
            elif p.startswith("/api/rollout_frame/"):
                fidx = int(p.rsplit("/", 1)[1])
                self._send("image/jpeg", s.render_rollout_frame(fidx, cam))
            else:
                self.send_error(404)
        except (ValueError, IndexError, KeyError, RuntimeError) as exc:
            self._send("text/plain", str(exc).encode(), 400)

    def do_POST(self) -> None:
        parsed = urlsplit(self.path)
        p = parsed.path
        s: ExplorerSession = self.server.session
        try:
            if p.startswith("/api/rollout/"):
                idx = int(p.rsplit("/", 1)[1])
                self._send("application/json", json.dumps(s.run_rollout(idx)).encode())
            else:
                self.send_error(404)
        except (ValueError, IndexError, RuntimeError) as exc:
            self._send("text/plain", str(exc).encode(), 400)


class ExplorerServer(HTTPServer):
    session: ExplorerSession | None = None

    def server_close(self) -> None:
        super().server_close()
        if self.session is not None:
            self.session.close()
            self.session = None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, default=Path("configs/reset_bank.npz"))
    parser.add_argument("--port", type=int, default=8786)
    parser.add_argument("--sim-lib", type=Path, default=None)
    args = parser.parse_args()

    server = ExplorerServer(("127.0.0.1", args.port), Handler)
    try:
        server.session = ExplorerSession(args.bank, lib_path=args.sim_lib)
        print(f"Reset Bank Explorer running at http://127.0.0.1:{server.server_port}", flush=True)
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
