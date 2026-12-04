"use strict";

// Scores the page can show, in order. A score only shows when at least one
// video has it, so a run without libvmaf does not fill the page with "n/a".
const SCORES = [
  { key: "vmaf", label: "VMAF", digits: 2, unit: "" },
  { key: "vmaf_neg", label: "VMAF-NEG", digits: 2, unit: "" },
  { key: "psnr_y", label: "PSNR-Y", digits: 2, unit: " dB" },
  { key: "ssim", label: "SSIM", digits: 4, unit: "" },
];

// Sync limits, in frames. Small drift is fixed by nudging the follower's
// speed, because a seek makes a video stop for a moment. Only big drift,
// like after a stall, is fixed with a seek.
const IN_SYNC_FRAMES = 1;
const NUDGE_AFTER_FRAMES = 0.5;
const SEEK_AFTER_FRAMES = 6;
const MAX_NUDGE = 0.1; // Never change a follower's speed by more than 10 percent.
const SEEK_COOLDOWN_MS = 1000;
// A video that is short on data for this long counts as stalled. Shorter
// gaps happen on every seek and are not real stalls.
const STALL_AFTER_MS = 250;

const state = {
  session: null,
  videos: [], // The first video leads. The others follow it.
  cards: [],
  fps: 30,
  clipS: 0,
  wantPlay: false,
  stalled: false,
  waitingSinceMs: 0,
  speed: 1,
  zoom: 1,
  dragging: false,
  driftFrames: 0,
  lastSeekMs: [],
  playbackFps: [],
  fpsSamples: [],
  lastFpsMs: 0,
  segmentIndex: -1,
  shownScores: [],
};

const $ = (id) => document.getElementById(id);
const clamp = (value, low, high) => Math.min(high, Math.max(low, value));

function formatTime(seconds) {
  const minutes = Math.floor(seconds / 60);
  const rest = seconds - minutes * 60;
  return `${String(minutes).padStart(2, "0")}:${rest.toFixed(2).padStart(5, "0")}`;
}

function formatScore(value, score) {
  return value === null || value === undefined
    ? "n/a"
    : `${value.toFixed(score.digits)}${score.unit}`;
}

function formatKbps(value) {
  return value === null || value === undefined
    ? "n/a"
    : `${value.toFixed(1)} kbps`;
}

function showError(message) {
  const box = $("error");
  box.textContent = message;
  box.hidden = false;
}

// Bicubic is the anchor. Every other chain runs a model, so it shows on the
// neural video. The session can say this per chain.
function chainAnchor(chainId) {
  const chain = (state.session.chains || []).find(
    (c) => c.chain_id === chainId,
  );
  if (chain) {
    return chain.anchor;
  }
  return chainId === "bicubic" ? "bicubic" : "neural";
}

async function start() {
  let session;
  try {
    const response = await fetch("/api/session");
    session = await response.json();
    if (!response.ok) {
      throw new Error(session.error || `HTTP ${response.status}`);
    }
  } catch (error) {
    showError(`Could not load the session: ${error.message}`);
    return;
  }

  state.session = session;
  state.fps = session.frame_rate_fps;
  state.clipS = session.total_frames / state.fps;
  state.shownScores = SCORES.filter((score) =>
    session.videos.some(
      (video) => video[score.key] !== null && video[score.key] !== undefined,
    ),
  );

  $("clip-info").textContent =
    `${session.clip_id}${session.genre ? ` (${session.genre})` : ""} · base rung ` +
    `${session.rung_id} · ${session.frame_rate_fps} fps · ${session.total_frames} frames · ` +
    `${session.segments.length} segments`;

  buildPlayers(session);
  buildStrip(session);
  buildSummary(session);
  wireControls();

  try {
    await Promise.all(state.videos.map(waitForMetadata));
  } catch (error) {
    showError(error.message);
    return;
  }
  // Use the shortest video so no player runs past its end.
  state.clipS = Math.min(
    state.clipS,
    ...state.videos.map((video) => video.duration),
  );
  seekToFrame(0);
  renderOverlays();
  requestAnimationFrame(tick);
}

function waitForMetadata(video) {
  return new Promise((resolve, reject) => {
    if (video.readyState >= HTMLMediaElement.HAVE_METADATA) {
      resolve();
      return;
    }
    video.addEventListener("loadedmetadata", resolve, { once: true });
    video.addEventListener(
      "error",
      () =>
        reject(
          new Error(`Could not load ${video.dataset.label} (${video.src}).`),
        ),
      { once: true },
    );
  });
}

function buildPlayers(session) {
  const players = $("players");
  players.style.setProperty(
    "--columns",
    session.videos.length === 4 ? 2 : session.videos.length,
  );

  session.videos.forEach((info, index) => {
    const card = document.createElement("article");
    card.className = "card";
    card.dataset.anchor = info.anchor;

    const head = document.createElement("div");
    head.className = "card-head";
    const title = document.createElement("strong");
    title.textContent = index === 0 ? `${info.label} (leader)` : info.label;
    const badge = document.createElement("span");
    badge.className = "badge";
    badge.textContent = "Picked for this segment";
    head.append(title, badge);

    const frameBox = document.createElement("div");
    frameBox.className = "frame-box";
    const video = document.createElement("video");
    video.muted = true;
    video.playsInline = true;
    video.preload = "auto";
    video.dataset.label = info.label;
    video.src = `/${info.file}`;
    video.addEventListener("error", () =>
      showError(`Could not play ${info.label}.`),
    );
    const overlay = document.createElement("div");
    overlay.className = "overlay";
    frameBox.append(video, overlay);
    frameBox.addEventListener("mousemove", (event) =>
      moveZoom(event, frameBox),
    );

    card.append(head, frameBox);
    players.append(card);
    state.videos.push(video);
    state.cards.push(card);
    state.lastSeekMs.push(0);
    state.playbackFps.push(null);
    state.fpsSamples.push(null);
  });

  // When the leader ends, loop or stop. The followers are moved with it.
  state.videos[0].addEventListener("ended", () => {
    if ($("loop").checked && state.wantPlay) {
      seekToFrame(0);
      playVideos();
    } else {
      pauseAll();
    }
  });
}

function buildStrip(session) {
  const strip = $("strip");
  session.segments.forEach((segment) => {
    const block = document.createElement("div");
    const chain = segment.chain_id;
    block.className = `segment ${chain ? chainAnchor(chain) : "none"}`;
    block.style.flex = `${segment.end_frame - segment.start_frame + 1} 1 0`;
    block.textContent = chain || "not picked";
    block.title =
      `Segment ${segment.segment_id}: frames ${segment.start_frame}-${segment.end_frame} ` +
      `(${formatTime(segment.start_s)} to ${formatTime(segment.end_s)}), ` +
      `chain: ${chain || "not picked yet"}`;
    strip.insertBefore(block, $("playhead"));
  });

  // Clicking jumps to the start of a segment, since that is where the chain changes.
  strip.addEventListener("click", (event) => {
    const box = strip.getBoundingClientRect();
    const frame = Math.floor(
      ((event.clientX - box.left) / box.width) * session.total_frames,
    );
    const segment = segmentAtFrame(frame);
    seekToFrame(segment.start_frame);
  });

  const legend = $("legend");
  const used = [
    ...new Set(session.segments.map((s) => s.chain_id).filter(Boolean)),
  ];
  used.forEach((chain) => {
    const item = document.createElement("span");
    const anchor = chainAnchor(chain);
    item.style.setProperty("--swatch", `var(--${anchor})`);
    item.textContent = `${chain} picked (shows on ${anchor} video)`;
    legend.append(item);
  });
  if (!used.length) {
    legend.textContent =
      "The compiler has not picked chains for this clip yet.";
  }
}

function buildSummary(session) {
  const head = document.createElement("tr");
  [
    "Video",
    "Bitrate",
    ...state.shownScores.map((score) => score.label),
  ].forEach((text) => {
    const cell = document.createElement("th");
    cell.textContent = text;
    head.append(cell);
  });
  $("summary-head").append(head);

  const bicubic = session.videos.find((video) => video.anchor === "bicubic");
  session.videos.forEach((video) => {
    const row = document.createElement("tr");
    const cells = [video.label, formatKbps(video.kbps)];
    row.append(...cells.map(textCell));
    state.shownScores.forEach((score) => {
      const cell = textCell(formatScore(video[score.key], score));
      // Show the change against bicubic, the anchor we compare against.
      const base = bicubic ? bicubic[score.key] : null;
      if (
        video !== bicubic &&
        base !== null &&
        base !== undefined &&
        video[score.key] != null
      ) {
        const delta = video[score.key] - base;
        const note = document.createElement("span");
        note.className = delta >= 0 ? "delta-good" : "delta-bad";
        note.textContent = ` (${delta >= 0 ? "+" : ""}${delta.toFixed(score.digits)})`;
        cell.append(note);
      }
      row.append(cell);
    });
    $("summary-body").append(row);
  });
}

function textCell(text) {
  const cell = document.createElement("td");
  cell.textContent = text;
  return cell;
}

function wireControls() {
  $("play").addEventListener("click", togglePlay);
  $("prev-frame").addEventListener("click", () => stepFrames(-1));
  $("next-frame").addEventListener("click", () => stepFrames(1));

  const seek = $("seek");
  seek.addEventListener("pointerdown", () => (state.dragging = true));
  seek.addEventListener("pointerup", () => (state.dragging = false));
  seek.addEventListener("input", () => {
    seekToFrame(Math.floor((seek.value / 1000) * state.clipS * state.fps));
  });

  $("speed").addEventListener("change", (event) => {
    state.speed = Number(event.target.value);
    state.videos.forEach((video) => (video.playbackRate = state.speed));
  });
  $("zoom").addEventListener("change", (event) =>
    setZoom(Number(event.target.value)),
  );
  $("overlay").addEventListener("change", (event) => {
    document.body.classList.toggle("hide-overlay", !event.target.checked);
  });

  document.addEventListener("keydown", (event) => {
    if (event.target.tagName === "SELECT") {
      return;
    }
    if (event.code === "Space") {
      event.preventDefault();
      togglePlay();
    } else if (event.code === "ArrowLeft") {
      event.preventDefault();
      stepFrames(-1);
    } else if (event.code === "ArrowRight") {
      event.preventDefault();
      stepFrames(1);
    } else if (event.key === "z" || event.key === "Z") {
      const next = { 1: 2, 2: 4, 4: 1 }[state.zoom];
      $("zoom").value = String(next);
      setZoom(next);
    } else if (event.key === "o" || event.key === "O") {
      $("overlay").checked = !$("overlay").checked;
      document.body.classList.toggle("hide-overlay", !$("overlay").checked);
    }
  });
}

function togglePlay() {
  if (state.wantPlay) {
    pauseAll();
  } else {
    playAll();
  }
}

function playAll() {
  state.wantPlay = true;
  $("play").textContent = "Pause";
  if (state.videos[0].currentTime >= state.clipS - 1 / state.fps) {
    seekToFrame(0);
  }
  alignFollowers();
  playVideos();
}

function playVideos() {
  state.videos.forEach((video) => (video.playbackRate = state.speed));
  Promise.all(state.videos.map((video) => video.play())).catch((error) => {
    // AbortError means our own pause() came first, like during a stall. That is expected.
    if (error.name === "AbortError") {
      return;
    }
    showError(`The browser stopped playback: ${error.message}`);
    pauseAll();
  });
}

// Pausing also puts every video on the same frame, so a paused picture is a
// fair side-by-side comparison.
function pauseAll() {
  state.wantPlay = false;
  state.stalled = false;
  $("play").textContent = "Play";
  state.videos.forEach((video) => video.pause());
  seekToFrame(currentFrame());
}

function stepFrames(count) {
  if (state.wantPlay) {
    pauseAll();
  }
  seekToFrame(currentFrame() + count);
}

function currentFrame() {
  const frame = Math.floor(state.videos[0].currentTime * state.fps + 1e-6);
  return clamp(frame, 0, state.session.total_frames - 1);
}

// Seek to the middle of a frame, not its edge, so every browser and every
// video lands on the same frame even with rounding.
function seekToFrame(frame) {
  const lastFrame = Math.floor(state.clipS * state.fps) - 1;
  const target = (clamp(frame, 0, Math.max(0, lastFrame)) + 0.5) / state.fps;
  state.videos.forEach((video) => (video.currentTime = target));
}

// Only seek a follower that is really off, since every seek costs a moment.
function alignFollowers() {
  const leaderTime = state.videos[0].currentTime;
  state.videos.slice(1).forEach((video) => {
    if (Math.abs(video.currentTime - leaderTime) * state.fps > 0.25) {
      video.currentTime = leaderTime;
    }
  });
}

function tick(now) {
  const leaderTime = state.videos[0].currentTime;
  if (state.wantPlay) {
    keepInSync(leaderTime, now);
  } else {
    state.driftFrames = measureDrift(leaderTime);
  }
  updateTimeline(leaderTime);
  updateSegment(leaderTime);
  updatePlaybackFps(now);
  updateSyncStatus();
  requestAnimationFrame(tick);
}

function measureDrift(leaderTime) {
  const drifts = state.videos
    .slice(1)
    .map((video) => Math.abs(video.currentTime - leaderTime) * state.fps);
  return drifts.length ? Math.max(...drifts) : 0;
}

function keepInSync(leaderTime, now) {
  // If any video runs out of data, pause them all until every one can play,
  // so a slow video does not fall behind.
  const buffering = state.videos.some(
    (video) =>
      !video.ended &&
      !video.seeking &&
      video.readyState < HTMLMediaElement.HAVE_FUTURE_DATA,
  );
  if (buffering) {
    state.waitingSinceMs = state.waitingSinceMs || now;
    if (!state.stalled && now - state.waitingSinceMs > STALL_AFTER_MS) {
      state.stalled = true;
      state.videos.forEach((video) => video.pause());
    }
    return;
  }
  state.waitingSinceMs = 0;
  if (state.stalled) {
    state.stalled = false;
    alignFollowers();
    playVideos();
    return;
  }

  let worst = 0;
  state.videos.slice(1).forEach((video, i) => {
    const index = i + 1;
    if (video.seeking) {
      return; // Its time is not settled yet.
    }
    // Positive drift means the follower is ahead of the leader.
    const drift = (video.currentTime - leaderTime) * state.fps;
    worst = Math.max(worst, Math.abs(drift));
    if (Math.abs(drift) > SEEK_AFTER_FRAMES) {
      if (now - state.lastSeekMs[index] > SEEK_COOLDOWN_MS) {
        state.lastSeekMs[index] = now;
        video.currentTime = leaderTime;
      }
      video.playbackRate = state.speed;
    } else if (Math.abs(drift) > NUDGE_AFTER_FRAMES) {
      const change = clamp(-drift * 0.03, -MAX_NUDGE, MAX_NUDGE);
      video.playbackRate = state.speed * (1 + change);
    } else {
      video.playbackRate = state.speed;
    }
  });
  // Smooth the number so the status does not flicker every frame.
  state.driftFrames = state.driftFrames * 0.9 + worst * 0.1;
}

function updateTimeline(leaderTime) {
  const fraction = state.clipS ? clamp(leaderTime / state.clipS, 0, 1) : 0;
  if (!state.dragging) {
    $("seek").value = String(Math.round(fraction * 1000));
  }
  $("playhead").style.left = `calc(${fraction * 100}% - 1px)`;
  $("time").textContent =
    `${formatTime(leaderTime)} / ${formatTime(state.clipS)}`;
  $("frame").textContent =
    `frame ${currentFrame() + 1} / ${state.session.total_frames}`;
}

function segmentAtFrame(frame) {
  const segments = state.session.segments;
  return (
    segments.find((s) => frame >= s.start_frame && frame <= s.end_frame) ||
    segments[segments.length - 1]
  );
}

function updateSegment() {
  const segment = segmentAtFrame(currentFrame());
  const index = state.session.segments.indexOf(segment);
  if (index === state.segmentIndex) {
    return;
  }
  state.segmentIndex = index;
  document.querySelectorAll(".segment").forEach((block, i) => {
    block.classList.toggle("current", i === index);
  });
  const pickedAnchor = segment.chain_id ? chainAnchor(segment.chain_id) : null;
  state.cards.forEach((card) => {
    card.classList.toggle("picked", card.dataset.anchor === pickedAnchor);
  });
  renderOverlays();
}

// Count frames each video really shows per second, so we can see playback
// keeps up. getVideoPlaybackQuality works in Chrome, Safari, and Firefox.
function updatePlaybackFps(now) {
  if (now - state.lastFpsMs < 1000) {
    return;
  }
  const elapsedS = (now - state.lastFpsMs) / 1000;
  state.lastFpsMs = now;
  state.videos.forEach((video, index) => {
    if (!video.getVideoPlaybackQuality) {
      return;
    }
    const quality = video.getVideoPlaybackQuality();
    const shown = quality.totalVideoFrames - quality.droppedVideoFrames;
    const last = state.fpsSamples[index];
    state.fpsSamples[index] = shown;
    const playing = state.wantPlay && !video.paused;
    state.playbackFps[index] =
      playing && last !== null && elapsedS < 2
        ? (shown - last) / elapsedS
        : null;
  });
  renderOverlays();
}

function updateSyncStatus() {
  const dot = $("sync-dot");
  const text = $("sync-text");
  const drift = state.driftFrames.toFixed(1);
  if (state.stalled) {
    dot.className = "dot warn";
    text.textContent = "Buffering, all videos paused";
  } else if (state.driftFrames <= IN_SYNC_FRAMES) {
    dot.className = "dot good";
    text.textContent = `In sync · drift ${drift} frames`;
  } else {
    dot.className = "dot warn";
    text.textContent = `Catching up · drift ${drift} frames`;
  }
}

function renderOverlays() {
  const session = state.session;
  const segment = session.segments[state.segmentIndex] || session.segments[0];
  session.videos.forEach((info, index) => {
    const lines = [];
    const fps = state.playbackFps[index];
    const fpsText = fps === null ? "" : ` (playing ${fps.toFixed(1)})`;
    lines.push(
      `${formatKbps(info.kbps)} · ${session.frame_rate_fps} fps${fpsText}`,
    );
    const clipScores = state.shownScores.map(
      (score) => `${score.label} ${formatScore(info[score.key], score)}`,
    );
    if (clipScores.length) {
      lines.push(`Clip: ${clipScores.join(" · ")}`);
    }
    const segmentScores = (segment.scores || {})[info.anchor];
    if (segmentScores) {
      const parts = state.shownScores
        .filter((score) => segmentScores[score.key] !== undefined)
        .map(
          (score) =>
            `${score.label} ${formatScore(segmentScores[score.key], score)}`,
        );
      if (parts.length) {
        lines.push(`Segment ${segment.segment_id}: ${parts.join(" · ")}`);
      }
    }
    state.cards[index].querySelector(".overlay").textContent = lines.join("\n");
  });
}

// Zoom every video to the same spot, so the same detail is compared.
function setZoom(zoom) {
  state.zoom = zoom;
  document.body.classList.toggle("zoomed", zoom > 1);
  state.videos.forEach(
    (video) => (video.style.transform = zoom > 1 ? `scale(${zoom})` : ""),
  );
}

function moveZoom(event, frameBox) {
  if (state.zoom <= 1) {
    return;
  }
  const box = frameBox.getBoundingClientRect();
  const x = clamp(((event.clientX - box.left) / box.width) * 100, 0, 100);
  const y = clamp(((event.clientY - box.top) / box.height) * 100, 0, 100);
  state.videos.forEach(
    (video) => (video.style.transformOrigin = `${x}% ${y}%`),
  );
}

start();
