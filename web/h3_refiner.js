import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const EXT_NAME = "ComfyUI.H3Refiner";
const NODE_CLASS = "ComfyUIH3Refiner";
const PROP_IO_KEY = "h3r_io_collapsed";

const RAW_WIDGET_NAMES = [
    "target_mode", "face_detector", "hand_detector", "sam_model_name",
    "face_canvas_size", "hand_canvas_size",
    "steps", "sampler_name", "scheduler", "seed", "control_after_generate",
    "face_denoise", "hand_denoise", "face_prompt", "hand_prompt", "ui_state",
];
const RAW_WIDGET_SET = new Set(RAW_WIDGET_NAMES);

const IO_SLOT_PATTERN = /^(model|clip|vae_video|vae_audio|face_ref_image|images|audio|compare_images|preview|fps|report)$/i;

const DEFAULT_STATE = {
    video_path: "",
    range_mode: "all",       // "all" | "trim"
    trim_start: 0.0,
    trim_end: 1.0,
    snap_grid: false,
    confidence: 0.35,
    feather: 6,
    compare_tile_size: 256,
    target_face: null,       // null (Auto) or { id, label, scan_id, best_frame, norm_box, thumb, first_sec, last_sec, in_range }
    seed_mode: "randomize",  // "randomize" | "fixed"
    io_collapsed: false,
    active_tab: "refine",    // "refine" | "sampler"
    nodeSize: [480, 620],
};

function isSizePair(sz) {
    return (
        sz != null &&
        typeof sz.length === "number" &&
        sz.length >= 2 &&
        Number.isFinite(Number(sz[0])) &&
        Number.isFinite(Number(sz[1]))
    );
}

function isVueNodesMode() {
    return Boolean(
        (typeof window !== "undefined" && window.LiteGraph && window.LiteGraph.vueNodesMode) ||
        (typeof LiteGraph !== "undefined" && LiteGraph.vueNodesMode)
    );
}

function isLiveGraphNode(node) {
    if (!node || !node.graph || node.id == null || node.id === -1) return false;
    try {
        return node.graph.getNodeById(node.id) === node;
    } catch {
        return false;
    }
}

function sanitizeNullProps(node) {
    if (!node || !node.properties || typeof node.properties !== "object") return;
    for (const k of ["aux_id", "cnr_id", "ver"]) {
        if (node.properties[k] === null) delete node.properties[k];
    }
}

function hideWidget(node, w) {
    if (!w) return;
    w.hidden = true;
    if (!w.options) w.options = {};
    w.options.hidden = true;
    w.computeSize = () => [0, -4];
    w.computeLayoutSize = () => ({ minHeight: 0, maxHeight: 0, minWidth: 0 });
    w.draw = () => {};
    if (w.element && w.element.style) w.element.style.display = "none";
    if (w.inputEl && w.inputEl.style) w.inputEl.style.display = "none";
}

function removeStrayWidgetSlots(node) {
    if (!node || !Array.isArray(node.inputs)) return;
    for (let i = node.inputs.length - 1; i >= 0; i--) {
        const inp = node.inputs[i];
        if (inp && RAW_WIDGET_SET.has(inp.name) && inp.link == null) {
            node.removeInput(i);
        }
    }
}

function findWidget(node, name) {
    return (node.widgets || []).find((w) => w.name === name);
}

function fmtSec(sec) {
    if (!Number.isFinite(sec) || sec < 0) return "0.00s";
    return `${sec.toFixed(2)}s`;
}

function injectStyles() {
    if (document.getElementById("h3-refiner-css")) return;
    const style = document.createElement("style");
    style.id = "h3-refiner-css";
    style.textContent = `
/* ComfyUI Frontend 1.61+ (Nodes 2.0): flex-fill DOM widget cleanly */
:has(> .lg-node-widgets > .lg-node-widget .h3r-root) {
    min-height: 0px !important;
}
.lg-node-widget:has(.h3r-root) {
    flex: 1 1 0% !important;
    height: auto !important;
    min-height: 0px !important;
    align-items: stretch !important;
    grid-template-rows: minmax(0px, 1fr) !important;
    overflow: hidden !important;
}
.lg-node-widget:has(.h3r-root) > :has(.h3r-root) {
    align-self: stretch !important;
    height: 100% !important;
    min-height: 0px !important;
    grid-template-rows: minmax(0px, 1fr) !important;
}
.lg-node-widget:has(.h3r-root) > :has(.h3r-root) > :has(.h3r-root) {
    height: 100% !important;
    min-height: 0px !important;
    width: 100% !important;
    min-width: 0px !important;
    align-self: stretch !important;
}
.lg-node-widget .h3r-root {
    height: 100% !important;
    max-height: 100% !important;
    min-height: 0px !important;
    width: 100% !important;
    box-sizing: border-box !important;
}

.h3r-root {
    box-sizing: border-box;
    width: 100%;
    height: 100%;
    min-height: 0;
    display: flex;
    flex-direction: column;
    gap: 6px;
    padding: 6px 8px;
    background: #14171f;
    color: #e2e8f0;
    font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    font-size: 11px;
    border-radius: 6px;
    overflow: hidden;
    user-select: none;
}
.h3r-root * { box-sizing: border-box; }
.h3r-row { display: flex; align-items: center; gap: 6px; flex-wrap: nowrap; flex-shrink: 0; }
.h3r-header {
    display: flex; align-items: center; justify-content: space-between;
    gap: 6px; padding-bottom: 4px; border-bottom: 1px solid #262c3a; flex-shrink: 0;
}
.h3r-title { font-weight: 700; font-size: 12px; color: #93c5fd; letter-spacing: 0.2px; white-space: nowrap; }
.h3r-btn {
    background: #232938; color: #e2e8f0; border: 1px solid #374151;
    border-radius: 4px; padding: 3px 7px; font-size: 11px; cursor: pointer;
    transition: background 0.12s, border-color 0.12s;
    white-space: nowrap;
}
.h3r-btn:hover { background: #2f374a; border-color: #60a5fa; }
.h3r-btn.h3r-play-btn { background: #4cc9f0; border-color: #4cc9f0; color: #0b0e14; font-weight: 700; }
.h3r-btn.h3r-play-btn:hover { background: #72d6f5; border-color: #72d6f5; color: #0b0e14; }
.h3r-btn.active { background: #2563eb; border-color: #60a5fa; color: #fff; font-weight: 600; }
.h3r-io-btn {
    display: inline-flex;
    align-items: center;
    gap: 3px;
    padding: 2px 7px;
    border-radius: 4px;
    border: 1px solid #3c4a64;
    background: #243247;
    color: #d6e4f7;
    font-size: 10px;
    font-weight: 600;
    cursor: pointer;
    white-space: nowrap;
    flex-shrink: 0;
    transition: background 0.12s, border-color 0.12s, color 0.12s;
}
.h3r-io-btn:hover { background: #2e405b; color: #fff; }
.h3r-io-btn.collapsed {
    background: #1a2636;
    border-color: #38bdf8;
    color: #7dd3fc;
}
.h3r-pill-group { display: flex; gap: 3px; }
.h3r-badge {
    font-size: 10px; padding: 2px 6px; border-radius: 99px;
    background: #14532d; color: #86efac; border: 1px solid #166534;
}
.h3r-stage {
    position: relative; width: 100%; flex: 0 1 148px; min-height: 88px;
    background: #0b0d12; border: 1px solid #262c3a; border-radius: 5px;
    display: flex; align-items: center; justify-content: center; overflow: hidden;
}
.h3r-video { width: 100%; height: 100%; object-fit: contain; background: #000; }
.h3r-empty {
    color: #64748b; text-align: center; padding: 10px; font-size: 11px; line-height: 1.5;
}
.h3r-trim-wrap {
    display: flex; flex-direction: column; gap: 4px; flex-shrink: 0;
    background: #191d28; border: 1px solid #262c3a; border-radius: 5px; padding: 6px;
}
.h3r-trim-bar {
    position: relative; height: 24px; background: #0f121a;
    border: 1px solid #334155; border-radius: 4px; cursor: pointer;
    overflow: hidden; touch-action: none;
}
.h3r-trim-sel {
    position: absolute; top: 0; bottom: 0;
    background: rgba(59, 130, 246, 0.32);
    border-left: 2px solid #3b82f6; border-right: 2px solid #3b82f6;
    pointer-events: none;
}
.h3r-trim-playhead {
    position: absolute; top: 0; bottom: 0; width: 2px; background: #facc15; pointer-events: none; z-index: 2;
}
.h3r-handle {
    position: absolute; top: 0; bottom: 0; width: 12px;
    background: #3b82f6; cursor: ew-resize; z-index: 4;
    display: flex; align-items: center; justify-content: center;
    touch-action: none;
}
.h3r-handle:hover { background: #60a5fa; }
.h3r-handle::after {
    content: ""; width: 2px; height: 10px; background: #fff; border-radius: 1px;
}
.h3r-tab-container {
    display: flex; flex-direction: column; flex: 1 1 0%; min-height: 0;
}
.h3r-tabs {
    display: flex; align-items: flex-end; gap: 2px;
    border-bottom: 1px solid #2f384d; padding: 0 2px; flex-shrink: 0;
}
.h3r-tab {
    position: relative;
    background: #181c26; color: #94a3b8;
    border: 1px solid #262c3a; border-bottom: none;
    border-radius: 6px 6px 0 0;
    padding: 5px 12px 4px 12px;
    font-size: 11px; font-weight: 500;
    cursor: pointer; white-space: nowrap;
    margin-bottom: -1px;
    transition: background 0.12s, color 0.12s, border-color 0.12s;
}
.h3r-tab:hover { background: #202636; color: #e2e8f0; }
.h3r-tab.active {
    background: #1b2130; color: #f8fafc; font-weight: 600;
    border-color: #2f384d;
    border-bottom: 1px solid #1b2130;
    box-shadow: inset 0 2px 0 0 #3b82f6;
    z-index: 2;
}
.h3r-panel {
    display: flex; flex-direction: column; gap: 6px;
    overflow-y: auto; flex: 1 1 0%; min-height: 0;
    background: #1b2130;
    border: 1px solid #2f384d; border-top: none;
    border-radius: 0 0 6px 6px;
    padding: 8px;
}
.h3r-grid {
    display: grid; grid-template-columns: 1fr 1fr; gap: 6px;
}
.h3r-face-box {
    display: flex; flex-direction: column; gap: 5px;
    background: #131824; border: 1px solid #2b3548; border-radius: 5px; padding: 6px;
}
.h3r-face-hdr {
    display: flex; align-items: center; justify-content: space-between; gap: 6px;
}
.h3r-face-status {
    font-size: 10px; color: #94a3b8; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
}
.h3r-face-strip {
    display: flex; align-items: stretch; gap: 5px; overflow-x: auto; padding-bottom: 2px;
}
.h3r-face-card {
    display: flex; flex-direction: column; align-items: center; justify-content: center;
    gap: 2px; min-width: 58px; max-width: 68px; padding: 4px;
    background: #0d1118; border: 1.5px solid #2b3548; border-radius: 5px;
    cursor: pointer; flex-shrink: 0; transition: border-color 0.12s, background 0.12s;
}
.h3r-face-card:hover { border-color: #60a5fa; background: #161e2e; }
.h3r-face-card.active {
    border-color: #38bdf8; background: #16283d;
    box-shadow: 0 0 0 1px rgba(56, 189, 248, 0.35);
}
.h3r-face-thumb {
    width: 44px; height: 44px; border-radius: 4px; object-fit: cover; background: #000;
}
.h3r-face-meta {
    font-size: 9px; color: #cbd5e1; text-align: center; line-height: 1.15; white-space: nowrap;
}
.h3r-face-sub {
    font-size: 8px; color: #64748b; text-align: center; white-space: nowrap;
}
.h3r-face-sub.warn { color: #f59e0b; }
.h3r-field { display: flex; flex-direction: column; gap: 2px; min-width: 0; }
.h3r-label { font-size: 10px; color: #94a3b8; display: flex; justify-content: space-between; white-space: nowrap; }
.h3r-input, .h3r-select, .h3r-textarea {
    width: 100%; background: #0f121a; color: #f1f5f9;
    border: 1px solid #334155; border-radius: 4px; padding: 3px 6px;
    font-size: 11px; outline: none;
}
.h3r-input:focus, .h3r-select:focus, .h3r-textarea:focus { border-color: #60a5fa; }
.h3r-num-box {
    display: flex; align-items: stretch; width: 100%;
    background: #0f121a; border: 1px solid #334155; border-radius: 4px;
    overflow: hidden; cursor: ew-resize;
}
.h3r-num-box:focus-within { border-color: #60a5fa; }
.h3r-num-input {
    flex: 1 1 auto; min-width: 0; width: 100%;
    background: transparent; color: #f1f5f9; border: none; outline: none;
    padding: 3px 6px; font-size: 11px; cursor: ew-resize;
    -moz-appearance: textfield;
}
.h3r-num-input::-webkit-outer-spin-button,
.h3r-num-input::-webkit-inner-spin-button {
    -webkit-appearance: none;
    margin: 0;
}
.h3r-step-col {
    display: flex; flex-direction: column; width: 18px; flex-shrink: 0;
    border-left: 1px solid #2b3548; background: #161b26;
}
.h3r-step-btn {
    flex: 1 1 50%; display: flex; align-items: center; justify-content: center;
    background: transparent; color: #94a3b8; border: none; padding: 0; margin: 0;
    font-size: 8px; line-height: 1; cursor: pointer;
}
.h3r-step-btn:first-child { border-bottom: 1px solid #2b3548; }
.h3r-step-btn:hover { background: #263147; color: #f8fafc; }
.h3r-step-btn:active { background: #2563eb; color: #ffffff; }
.h3r-seed-inp {
    box-sizing: border-box;
    flex: 1 1 auto; min-width: 0; height: 24px;
    background: #0d1118; color: #f1f5f9;
    border: 1px solid #253042; border-radius: 5px;
    padding: 0 8px; font-family: inherit; font-size: 11px; font-weight: 500;
    text-align: right; font-variant-numeric: tabular-nums;
    outline: none;
}
.h3r-seed-inp:focus { border-color: #38bdf8; }
.h3r-seed-icon-btn {
    box-sizing: border-box;
    display: inline-flex; align-items: center; justify-content: center;
    width: 24px; height: 24px; padding: 0; flex-shrink: 0;
    background: #141c29; color: #64748b;
    border: 1px solid #2a364a; border-radius: 5px; cursor: pointer;
    transition: background 0.12s, border-color 0.12s, color 0.12s;
}
.h3r-seed-icon-btn:hover { background: #1e2a3d; color: #cbd5e1; }
.h3r-seed-icon-btn.active {
    background: #162436; border-color: #38bdf8; color: #7dd3fc;
}
.h3r-textarea { resize: vertical; min-height: 44px; font-family: inherit; user-select: text; }
.h3r-progress-wrap {
    display: flex; flex-direction: column; gap: 3px; flex-shrink: 0;
    padding-top: 4px; border-top: 1px solid #262c3a;
}
.h3r-progress-track {
    width: 100%; height: 6px; background: #0f121a; border-radius: 99px; overflow: hidden;
    border: 1px solid #262c3a;
}
.h3r-progress-fill {
    height: 100%; width: 0%; background: linear-gradient(90deg, #3b82f6, #22c55e);
    transition: width 0.15s ease;
}
.h3r-progress-text {
    display: flex; justify-content: space-between; font-size: 10px; color: #94a3b8;
}
`;
    document.head.appendChild(style);
}

// ----------------------------------------------------------------------------
// Collapsible I/O Slots (Aligned with ComfyUI-jvXnodes / Context-Chain)
// ----------------------------------------------------------------------------

const _ioRegistry = new Map();
let _sharedIoObserver = null;
let _sharedIoTimer = null;
let _copyGuardInstalled = false;
let _execRecoveryInstalled = false;
const _execRecovery = {
    pendingFinish: false,
    activePromptId: "",
    receivedExecutedNodes: new Set(),
    recoveredPromptIds: new Set(),
    timerId: null,
    checking: false,
    dispatching: false,
    retries: 0,
};

function _cancelExecRecoveryTimer() {
    if (_execRecovery.timerId !== null) {
        clearTimeout(_execRecovery.timerId);
        _execRecovery.timerId = null;
    }
}

function _getPiniaExecutionStore() {
    if (typeof document === "undefined") return null;
    try {
        let root = document.querySelector("#vue-app");
        if (!root?.__vue_app__) {
            root = [...document.querySelectorAll("body > div")].find((el) => el.__vue_app__);
        }
        const pinia = root?.__vue_app__?.config?.globalProperties?.$pinia;
        return pinia?._s?.get?.("execution") || null;
    } catch {
        return null;
    }
}

function _isPiniaExecutionStuck(ex) {
    if (!ex) return false;
    try {
        if (ex.isIdle === false) return true;
        if (ex.activeJobId) return true;
        if (ex.queuedJobs && typeof ex.queuedJobs === "object" && Object.keys(ex.queuedJobs).length > 0) return true;
    } catch {}
    return false;
}

function _collectStalePiniaJobIds(ex) {
    const ids = new Set();
    if (!ex) return ids;
    try {
        if (ex.activeJobId) ids.add(String(ex.activeJobId));
        if (ex.queuedJobs && typeof ex.queuedJobs === "object") {
            for (const k of Object.keys(ex.queuedJobs)) {
                if (k) ids.add(String(k));
            }
        }
    } catch {}
    return ids;
}

function _clearStalePiniaExecutionStore(ex) {
    if (!ex) return;
    try {
        if (ex.queuedJobs && typeof ex.queuedJobs === "object") {
            for (const k of Object.keys(ex.queuedJobs)) delete ex.queuedJobs[k];
        }
        if ("activeJobId" in ex) ex.activeJobId = null;
        if ("executingNodeId" in ex) ex.executingNodeId = null;
        if (Array.isArray(ex.executingNodeIds)) ex.executingNodeIds.length = 0;
        if (Array.isArray(ex.runningJobIds)) ex.runningJobIds.length = 0;
        if (ex.nodeProgressStates && typeof ex.nodeProgressStates === "object") {
            for (const k of Object.keys(ex.nodeProgressStates)) delete ex.nodeProgressStates[k];
        }
        if (ex.nodeProgressStatesByJob && typeof ex.nodeProgressStatesByJob === "object") {
            for (const k of Object.keys(ex.nodeProgressStatesByJob)) delete ex.nodeProgressStatesByJob[k];
        }
    } catch {}
}

async function _fetchCompletedHistoryEntry(preferredPid) {
    try {
        if (preferredPid) {
            const r = await api.fetchApi(`/history/${encodeURIComponent(preferredPid)}`);
            if (r.ok) {
                const h = await r.json();
                if (h && typeof h === "object" && h[preferredPid]) {
                    return { pid: String(preferredPid), entry: h[preferredPid] };
                }
            }
        }
        const r2 = await api.fetchApi("/history?max_items=1");
        if (r2.ok) {
            const h2 = await r2.json();
            if (h2 && typeof h2 === "object") {
                const keys = Object.keys(h2);
                if (keys.length > 0) {
                    const lastKey = keys[keys.length - 1];
                    return { pid: String(lastKey), entry: h2[lastKey] };
                }
            }
        }
    } catch {}
    return { pid: preferredPid ? String(preferredPid) : "", entry: null };
}

function _replayMissingExecutedOutputs(pid, historyEntry) {
    if (!historyEntry || typeof historyEntry !== "object") return 0;
    const outputs = historyEntry.outputs;
    if (!outputs || typeof outputs !== "object") return 0;
    let replayed = 0;
    for (const [nodeId, nodeOutput] of Object.entries(outputs)) {
        const nid = String(nodeId);
        if (_execRecovery.receivedExecutedNodes.has(nid)) continue;
        if (!nodeOutput || typeof nodeOutput !== "object") continue;
        _execRecovery.receivedExecutedNodes.add(nid);
        replayed++;
        try {
            api?.dispatchEvent?.(new CustomEvent("executed", {
                detail: { node: nid, display_node: nid, output: nodeOutput, prompt_id: pid },
            }));
        } catch {}
    }
    return replayed;
}

async function _verifyAndClearGhostExecution() {
    if (_execRecovery.checking || _ioRegistry.size === 0) return;
    const exBefore = _getPiniaExecutionStore();
    const piniaStuck = _isPiniaExecutionStuck(exBefore);
    if (!_execRecovery.pendingFinish && !piniaStuck) return;

    _execRecovery.checking = true;
    let shouldRetry = false;
    try {
        const resp = await api.fetchApi("/queue");
        if (!resp.ok) return;
        const data = await resp.json();
        const running = Array.isArray(data?.queue_running) ? data.queue_running : [];
        const pending = Array.isArray(data?.queue_pending) ? data.queue_pending : [];
        if (running.length === 0 && pending.length === 0) {
            const exNow = _getPiniaExecutionStore();
            const staleIds = _collectStalePiniaJobIds(exNow);
            const prefPid = _execRecovery.activePromptId || [...staleIds][0] || "";
            const { pid: resolvedPid, entry } = await _fetchCompletedHistoryEntry(prefPid);
            const pid = resolvedPid || prefPid || "";

            if (_execRecovery.pendingFinish && prefPid && !entry && _execRecovery.retries < 4) {
                _execRecovery.retries++;
                shouldRetry = true;
                return;
            }

            _execRecovery.pendingFinish = false;
            _execRecovery.activePromptId = "";
            _execRecovery.retries = 0;

            const alreadyRecovered = pid && _execRecovery.recoveredPromptIds.has(pid);
            if (pid) {
                _execRecovery.recoveredPromptIds.add(pid);
                if (_execRecovery.recoveredPromptIds.size > 20) {
                    const firstKey = _execRecovery.recoveredPromptIds.values().next().value;
                    if (firstKey !== undefined) _execRecovery.recoveredPromptIds.delete(firstKey);
                }
            }

            const allClearIds = new Set(staleIds);
            if (pid) allClearIds.add(String(pid));
            const needClear = Boolean(!alreadyRecovered || _isPiniaExecutionStuck(exNow) || app?.runningNodeId != null);
            if (!needClear) return;

            _execRecovery.dispatching = true;
            try {
                if (!alreadyRecovered && entry) _replayMissingExecutedOutputs(pid, entry);
                if (typeof app !== "undefined" && "runningNodeId" in app) {
                    try { app.runningNodeId = null; } catch {}
                }
                api?.dispatchEvent?.(new CustomEvent("executing", { detail: null }));
                for (const jid of allClearIds) {
                    api?.dispatchEvent?.(new CustomEvent("execution_success", {
                        detail: { prompt_id: jid, timestamp: Date.now() },
                    }));
                }
                api?.dispatchEvent?.(new CustomEvent("status", {
                    detail: { exec_info: { queue_remaining: 0 } },
                }));
                if (_isPiniaExecutionStuck(exNow)) {
                    _clearStalePiniaExecutionStore(exNow);
                }
                app.canvas?.setDirty?.(true, true);
                app.graph?.setDirtyCanvas?.(true, true);
            } finally {
                _execRecovery.dispatching = false;
            }
        } else if ((_execRecovery.pendingFinish || piniaStuck) && _execRecovery.retries < 40) {
            _execRecovery.retries++;
            shouldRetry = true;
        }
    } catch {} finally {
        _execRecovery.checking = false;
        if (shouldRetry) _scheduleGhostExecutionCheck(1500, false);
    }
}

function _scheduleGhostExecutionCheck(delayMs = 1200, resetRetries = true) {
    if (_ioRegistry.size === 0) return;
    if (resetRetries) _execRecovery.retries = 0;
    _cancelExecRecoveryTimer();
    _execRecovery.timerId = setTimeout(() => {
        _execRecovery.timerId = null;
        _verifyAndClearGhostExecution();
    }, delayMs);
}

function _ensureExecRecoveryGuard() {
    if (_execRecoveryInstalled || typeof api === "undefined") return;
    _execRecoveryInstalled = true;
    api?.addEventListener?.("execution_start", (ev) => {
        const pid = ev?.detail?.prompt_id;
        if (pid) _execRecovery.activePromptId = String(pid);
        _execRecovery.pendingFinish = true;
        _execRecovery.receivedExecutedNodes.clear();
        _cancelExecRecoveryTimer();
    });
    api?.addEventListener?.("executed", (ev) => {
        if (_execRecovery.dispatching) return;
        const d = ev?.detail || {};
        const nid = d.node ?? d.display_node;
        if (nid !== undefined && nid !== null) _execRecovery.receivedExecutedNodes.add(String(nid));
        if (d.prompt_id) _execRecovery.activePromptId = String(d.prompt_id);
    });
    api?.addEventListener?.("executing", (ev) => {
        if (_execRecovery.dispatching) return;
        if (ev?.detail == null) {
            _scheduleGhostExecutionCheck(900);
        } else {
            _execRecovery.pendingFinish = true;
            _cancelExecRecoveryTimer();
        }
    });
    api?.addEventListener?.("execution_success", (ev) => {
        if (_execRecovery.dispatching) return;
        const pid = ev?.detail?.prompt_id;
        if (pid) _execRecovery.activePromptId = String(pid);
        _scheduleGhostExecutionCheck(800);
    });
    const markAborted = () => {
        if (_execRecovery.dispatching) return;
        _execRecovery.pendingFinish = false;
        _execRecovery.activePromptId = "";
        _cancelExecRecoveryTimer();
    };
    api?.addEventListener?.("execution_interrupted", markAborted);
    api?.addEventListener?.("execution_error", markAborted);
    api?.addEventListener?.("h3_refiner/progress", (ev) => {
        const d = ev?.detail || {};
        const p = Number(d.progress) || 0;
        if (p < 1.0) {
            if (!_execRecovery.pendingFinish) _execRecovery.receivedExecutedNodes.clear();
            _execRecovery.pendingFinish = true;
            _cancelExecRecoveryTimer();
        } else {
            _scheduleGhostExecutionCheck(1200);
        }
    });
    api?.addEventListener?.("status", (ev) => {
        if (_execRecovery.dispatching) return;
        const rem = Number(ev?.detail?.exec_info?.queue_remaining ?? -1);
        if (rem === 0 && _execRecovery.pendingFinish) _scheduleGhostExecutionCheck(600);
    });
    api?.addEventListener?.("reconnected", () => {
        if (_execRecovery.pendingFinish) _scheduleGhostExecutionCheck(500);
    });
    if (typeof document !== "undefined") {
        document.addEventListener("visibilitychange", () => {
            if (document.visibilityState === "visible" && _execRecovery.pendingFinish) {
                _scheduleGhostExecutionCheck(400);
            }
        });
    }
}

function _findNodeCard(node, rootEl) {
    if (!isLiveGraphNode(node)) return null;
    if (rootEl && !rootEl.isConnected) return null;

    if (rootEl && typeof rootEl.closest === "function") {
        const viaLgNode = rootEl.closest(".lg-node, .comfy-node");
        if (viaLgNode) return viaLgNode;
    }
    if (node?.id != null && typeof document !== "undefined") {
        const matches = document.querySelectorAll(
            `.lg-node[data-node-id="${node.id}"], .lg-node[data-id="${node.id}"], .comfy-node[data-node-id="${node.id}"], [data-node-id="${node.id}"]`
        );
        for (const el of matches) {
            if (el.querySelector?.('[data-slot-key], [data-slot-name], .lg-slot, .comfy-slot, [class*="slot"]')) {
                return el;
            }
        }
        if (matches.length > 0) return matches[0];
    }
    return null;
}

function _restoreSlotEl(el) {
    if (!el || !el.style) return;
    el.style.maxHeight = "";
    el.style.minHeight = "";
    el.style.height = "";
    el.style.overflow = "";
    el.style.paddingTop = "";
    el.style.paddingBottom = "";
    el.style.marginTop = "";
    el.style.marginBottom = "";
    el.style.borderTopWidth = "";
    el.style.borderBottomWidth = "";
    el.style.opacity = "";
    el.style.pointerEvents = "";
    if (el.dataset) delete el.dataset.h3rIoCollapsed;
}

function _collapseSlotEl(el) {
    if (!el || !el.style) return;
    el.style.maxHeight = "0px";
    el.style.minHeight = "0px";
    el.style.height = "0px";
    el.style.overflow = "hidden";
    el.style.paddingTop = "0px";
    el.style.paddingBottom = "0px";
    el.style.marginTop = "0px";
    el.style.marginBottom = "0px";
    el.style.borderTopWidth = "0px";
    el.style.borderBottomWidth = "0px";
    el.style.opacity = "0";
    el.style.pointerEvents = "none";
    if (el.dataset) el.dataset.h3rIoCollapsed = "1";
}

function _isHeaderEl(el) {
    if (!el || el.nodeType !== 1) return false;
    const cls = String(el.className || "").toLowerCase();
    return cls.includes("header") || cls.includes("title");
}

function _isForbiddenCollapseContainer(el, rootEl, card) {
    if (!el || el.nodeType !== 1 || el === card) return true;
    if (rootEl && (el === rootEl || el.contains(rootEl) || rootEl.contains(el))) return true;
    if (_isHeaderEl(el)) return true;

    const testId = String(el.getAttribute?.("data-testid") || "").toLowerCase();
    if (testId && !testId.includes("slot")) return true;

    const cls = String(el.className || "").toLowerCase();
    if (
        cls.includes("widget") ||
        cls.includes("node-body") ||
        cls.includes("node-content") ||
        cls.includes("inner-wrapper")
    ) {
        return true;
    }

    if (
        el.querySelector?.(
            '[class*="widget"], [data-widget-name], .dom-widget, canvas, video, audio, input, select, textarea'
        )
    ) {
        return true;
    }

    for (const ch of el.children || []) {
        if (_isHeaderEl(ch)) return true;
    }
    return false;
}

function _applyDomCollapse(node, rootEl, collapsed, slotPattern) {
    if (typeof document === "undefined" || !isLiveGraphNode(node) || !isVueNodesMode()) return;

    const card = _findNodeCard(node, rootEl);
    if (!card) return;

    if (!collapsed) {
        for (const el of card.querySelectorAll('[data-h3r-io-collapsed="1"]')) {
            _restoreSlotEl(el);
        }
        return;
    }

    for (const el of card.querySelectorAll('[data-h3r-io-collapsed="1"]')) {
        if (_isForbiddenCollapseContainer(el, rootEl, card)) _restoreSlotEl(el);
    }

    const candidates = new Set();
    const explicitSlots = card.querySelectorAll(
        '[data-slot-key], [data-slot-name], .lg-slot, .comfy-slot, .slot-row, [class*="node-slot"], [class*="lg-slot"]'
    );
    for (const el of explicitSlots) {
        if (_isForbiddenCollapseContainer(el, rootEl, card)) continue;
        candidates.add(el);
    }

    if (candidates.size === 0) {
        for (const el of card.querySelectorAll("div, span, li, label")) {
            if (rootEl && (el === rootEl || rootEl.contains(el) || el.contains(rootEl))) continue;
            if (el.children.length > 2) continue;
            const t = (el.textContent || "").trim();
            if (t && slotPattern.test(t)) {
                const row = el.closest('[class*="slot"], [class*="row"]') || el.parentElement;
                if (row && !_isForbiddenCollapseContainer(row, rootEl, card)) candidates.add(row);
            }
        }
    }

    if (candidates.size === 0) return;

    const containers = new Set();
    for (const sc of candidates) {
        let cur = sc;
        while (cur.parentElement && cur.parentElement !== card) {
            const parent = cur.parentElement;
            if (_isForbiddenCollapseContainer(parent, rootEl, card)) break;
            cur = parent;
        }
        containers.add(cur);
    }

    for (const c of containers) _collapseSlotEl(c);
}

function _recoverAllTrackedDomWidgets() {
    for (const [n, cfg] of [..._ioRegistry.entries()]) {
        if (!isLiveGraphNode(n)) {
            _ioRegistry.delete(n);
            continue;
        }
        cfg.ensureDomVisible();
        const isCollapsedNow = cfg.readAuthoritativeCollapsed();
        if (isVueNodesMode()) {
            cfg.clearCanvasSlotPositionsOnly();
            n.widgets_start_y = undefined;
            _applyDomCollapse(n, cfg.getRoot(), isCollapsedNow, cfg.slotPattern);
        }
        cfg.updateButtonLabel();
        n.setDirtyCanvas?.(true, true);
    }
    app.graph?.setDirtyCanvas?.(true, true);
}

function _ensureCopyGuard() {
    if (_copyGuardInstalled || typeof document === "undefined") return;
    _copyGuardInstalled = true;

    const scheduleRecovery = () => {
        if (_ioRegistry.size === 0) return;
        queueMicrotask(_recoverAllTrackedDomWidgets);
        requestAnimationFrame(_recoverAllTrackedDomWidgets);
        setTimeout(_recoverAllTrackedDomWidgets, 45);
    };

    document.addEventListener("copy", scheduleRecovery, true);
    document.addEventListener(
        "keydown",
        (e) => {
            if ((e.ctrlKey || e.metaKey) && !e.altKey && String(e.key || "").toLowerCase() === "c") {
                scheduleRecovery();
            }
        },
        true
    );
}

function _scheduleSharedIoSync(delayMs = 50) {
    if (_ioRegistry.size === 0) return;
    if (_sharedIoTimer) clearTimeout(_sharedIoTimer);
    _sharedIoTimer = setTimeout(() => {
        _sharedIoTimer = null;
        if (!isVueNodesMode()) return;
        _recoverAllTrackedDomWidgets();
    }, delayMs);
}

function _ensureSharedIoObserver() {
    if (_sharedIoObserver || typeof MutationObserver === "undefined" || typeof document === "undefined") return;
    const target = document.body || document.documentElement;
    if (!target) return;
    _sharedIoObserver = new MutationObserver((mutations) => {
        if (_ioRegistry.size === 0 || !isVueNodesMode()) return;
        for (const m of mutations) {
            if (!m.addedNodes || m.addedNodes.length === 0) continue;
            for (const added of m.addedNodes) {
                if (added && added.nodeType === 1) {
                    _scheduleSharedIoSync(50);
                    return;
                }
            }
        }
    });
    _sharedIoObserver.observe(target, { childList: true, subtree: true });
}

function installCollapsibleIoSlots(
    node,
    {
        buttonEl,
        getRoot,
        getCollapsed,
        setCollapsed,
        defaultW = 480,
        slotPattern = IO_SLOT_PATTERN,
        onAfterChange = null,
    }
) {
    try {
        const desc = Object.getOwnPropertyDescriptor(node, "imgs");
        if (desc && desc.configurable && typeof desc.get === "function") delete node.imgs;
    } catch {}

    const readAuthoritativeCollapsed = () => {
        if (typeof node?.__h3rSlotsCollapsed === "boolean") {
            return node.__h3rSlotsCollapsed;
        }
        const fromProp = Boolean(getCollapsed?.());
        if (node) node.__h3rSlotsCollapsed = fromProp;
        return fromProp;
    };

    const writeAuthoritativeCollapsed = (val) => {
        const next = Boolean(val);
        if (node) node.__h3rSlotsCollapsed = next;
        if (typeof setCollapsed === "function") setCollapsed(next);
        return next;
    };

    let followupRafId = null;
    let followupTimerId = null;
    const cancelFollowups = () => {
        if (followupRafId !== null) { cancelAnimationFrame(followupRafId); followupRafId = null; }
        if (followupTimerId !== null) { clearTimeout(followupTimerId); followupTimerId = null; }
    };

    const getOrigSlotLabel = (slot) => {
        if (!slot) return "";
        if (typeof slot.__h3rOrigLabel === "string" && slot.__h3rOrigLabel.trim() !== "") {
            return slot.__h3rOrigLabel;
        }
        const candidate =
            typeof slot.label === "string" && slot.label.trim() !== ""
                ? slot.label
                : String(slot.name || "");
        slot.__h3rOrigLabel = candidate;
        return candidate;
    };

    const ensureDomVisible = () => {
        if (!isLiveGraphNode(node)) return;
        const rootEl = typeof getRoot === "function" ? getRoot() : null;
        if (rootEl && rootEl.style) {
            if (rootEl.style.display === "none") rootEl.style.display = "flex";
            if (rootEl.style.visibility === "hidden") rootEl.style.visibility = "visible";
            if (rootEl.style.opacity === "0") rootEl.style.opacity = "1";
        }
    };

    const syncCanvasPositions = () => {
        if (!node) return;
        const nodeW = isSizePair(node.size) && node.size[0] > 0 ? node.size[0] : defaultW;
        const titleH = typeof LiteGraph !== "undefined" && LiteGraph.NODE_TITLE_HEIGHT ? LiteGraph.NODE_TITLE_HEIGHT : 30;
        const cy = -Math.round(titleH * 0.5);

        if (Array.isArray(node.inputs)) {
            for (const inp of node.inputs) {
                if (!inp) continue;
                getOrigSlotLabel(inp);
                if (!isSizePair(inp.pos)) inp.pos = [0, cy];
                else { inp.pos[0] = 0; inp.pos[1] = cy; }
                inp.label = " ";
            }
        }
        if (Array.isArray(node.outputs)) {
            for (const out of node.outputs) {
                if (!out) continue;
                getOrigSlotLabel(out);
                if (!isSizePair(out.pos)) out.pos = [nodeW, cy];
                else { out.pos[0] = nodeW; out.pos[1] = cy; }
                out.label = " ";
            }
        }
        node.widgets_start_y = 6;
    };

    const clearCanvasSlotPositionsOnly = () => {
        if (!node) return;
        if (Array.isArray(node.inputs)) {
            for (const inp of node.inputs) {
                if (!inp) continue;
                const orig = getOrigSlotLabel(inp);
                if (inp.pos !== undefined) delete inp.pos;
                if (inp.label !== orig) inp.label = orig;
            }
        }
        if (Array.isArray(node.outputs)) {
            for (const out of node.outputs) {
                if (!out) continue;
                const orig = getOrigSlotLabel(out);
                if (out.pos !== undefined) delete out.pos;
                if (out.label !== orig) out.label = orig;
            }
        }
    };

    const clearCanvasOverrides = () => {
        if (!node) return;
        clearCanvasSlotPositionsOnly();
        if (node.widgets_start_y !== undefined) node.widgets_start_y = undefined;
    };

    const applyCanvasMode = (collapsed) => {
        if (!isLiveGraphNode(node)) return;
        if (isVueNodesMode()) {
            clearCanvasSlotPositionsOnly();
            node.widgets_start_y = undefined;
            return;
        }
        if (collapsed) syncCanvasPositions();
        else clearCanvasOverrides();
    };

    const countConnections = () => {
        let inCount = 0;
        let outCount = 0;
        if (Array.isArray(node?.inputs)) {
            for (const inp of node.inputs) if (inp && inp.link != null) inCount++;
        }
        if (Array.isArray(node?.outputs)) {
            for (const out of node.outputs) if (out && Array.isArray(out.links) && out.links.length > 0) outCount++;
        }
        return { inCount, outCount };
    };

    const updateButtonLabel = () => {
        if (!buttonEl) return;
        const collapsed = readAuthoritativeCollapsed();
        const { inCount, outCount } = countConnections();
        const arrow = collapsed ? "▸" : "▾";
        const badge = inCount > 0 || outCount > 0 ? ` (${inCount}→${outCount})` : "";
        buttonEl.textContent = `${arrow} I/O${badge}`;
        buttonEl.classList.toggle("collapsed", collapsed);
    };

    const registryEntry = {
        getRoot,
        getCollapsed: readAuthoritativeCollapsed,
        readAuthoritativeCollapsed,
        updateButtonLabel,
        slotPattern,
        clearCanvasSlotPositionsOnly,
        ensureDomVisible,
    };

    const registerIfLive = () => {
        if (isLiveGraphNode(node)) {
            _ioRegistry.set(node, registryEntry);
            return true;
        }
        return false;
    };

    const renderCurrentState = (scheduleFollowup = true) => {
        cancelFollowups();
        updateButtonLabel();

        if (!registerIfLive()) {
            if (scheduleFollowup) {
                followupRafId = requestAnimationFrame(() => {
                    followupRafId = null;
                    if (!registerIfLive()) return;
                    renderCurrentState(false);
                });
            }
            return;
        }

        const collapsed = readAuthoritativeCollapsed();
        ensureDomVisible();
        applyCanvasMode(collapsed);
        _applyDomCollapse(node, getRoot(), collapsed, slotPattern);
        node.setDirtyCanvas?.(true, true);
        app.graph?.setDirtyCanvas?.(true, true);

        if (scheduleFollowup) {
            const reapply = () => {
                if (!isLiveGraphNode(node)) return;
                const cur = readAuthoritativeCollapsed();
                ensureDomVisible();
                if (isVueNodesMode()) {
                    clearCanvasSlotPositionsOnly();
                    node.widgets_start_y = undefined;
                    _applyDomCollapse(node, getRoot(), cur, slotPattern);
                } else if (cur) {
                    syncCanvasPositions();
                }
                updateButtonLabel();
                app.graph?.setDirtyCanvas?.(true, true);
            };
            followupRafId = requestAnimationFrame(() => { followupRafId = null; reapply(); });
            followupTimerId = setTimeout(() => { followupTimerId = null; reapply(); }, 60);
        }
    };

    const applyCollapse = (scheduleFollowup = true) => {
        writeAuthoritativeCollapsed(Boolean(getCollapsed?.()));
        renderCurrentState(scheduleFollowup);
    };

    if (buttonEl) {
        buttonEl.addEventListener("pointerdown", (e) => e.stopPropagation());
        buttonEl.addEventListener("mousedown", (e) => e.stopPropagation());
        buttonEl.addEventListener("click", (e) => {
            e.stopPropagation();
            e.preventDefault();
            const next = !readAuthoritativeCollapsed();
            writeAuthoritativeCollapsed(next);
            renderCurrentState(true);
            if (typeof onAfterChange === "function") onAfterChange(next);
        });
    }

    registerIfLive();
    _ensureSharedIoObserver();
    _ensureCopyGuard();
    _ensureExecRecoveryGuard();

    const prevOnAdded = node.onAdded;
    node.onAdded = function () {
        const res = prevOnAdded ? prevOnAdded.apply(this, arguments) : undefined;
        registerIfLive();
        renderCurrentState(true);
        return res;
    };

    const prevOnDrawBackground = node.onDrawBackground;
    node.onDrawBackground = function () {
        if (!isVueNodesMode() && isLiveGraphNode(this)) {
            if (readAuthoritativeCollapsed()) syncCanvasPositions();
            else if (this.widgets_start_y !== undefined) clearCanvasOverrides();
        }
        return prevOnDrawBackground ? prevOnDrawBackground.apply(this, arguments) : undefined;
    };

    const prevGetConnectionPos = node.getConnectionPos;
    node.getConnectionPos = function (isInput, slotNumber, out) {
        if (!isVueNodesMode() && isLiveGraphNode(this) && readAuthoritativeCollapsed()) {
            syncCanvasPositions();
        }
        return prevGetConnectionPos ? prevGetConnectionPos.apply(this, arguments) : out;
    };

    return {
        applyCollapse,
        updateButtonLabel,
        refreshCanvasIfCollapsed: () => {
            if (!isLiveGraphNode(node)) return;
            ensureDomVisible();
            if (!isVueNodesMode() && readAuthoritativeCollapsed()) syncCanvasPositions();
        },
        cleanup: () => {
            cancelFollowups();
            _ioRegistry.delete(node);
        },
    };
}

// ----------------------------------------------------------------------------
// Extension Registration
// ----------------------------------------------------------------------------

app.registerExtension({
    name: EXT_NAME,
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== NODE_CLASS) return;
        injectStyles();

        const onNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const r = onNodeCreated ? onNodeCreated.apply(this, arguments) : undefined;
            const node = this;
            sanitizeNullProps(node);

            for (const nm of RAW_WIDGET_NAMES) {
                hideWidget(node, findWidget(node, nm));
            }
            removeStrayWidgetSlots(node);

            const state = { ...DEFAULT_STATE, nodeSize: [...DEFAULT_STATE.nodeSize] };
            node._h3rState = state;

            const syncToWidgets = () => {
                const wState = findWidget(node, "ui_state");
                if (wState) wState.value = JSON.stringify(state);
            };

            const root = document.createElement("div");
            root.className = "h3r-root";
            node._h3rRootEl = root;

            // Prevent canvas zoom/key hijacking inside interactive inputs
            for (const evName of ["wheel", "keydown", "keyup", "keypress"]) {
                root.addEventListener(evName, (e) => {
                    if (
                        e.target &&
                        (e.target.tagName === "TEXTAREA" || e.target.tagName === "INPUT" || e.target.tagName === "SELECT")
                    ) {
                        e.stopPropagation();
                    }
                });
            }

            // 1. Header + I/O Collapse + Target Mode pills
            const header = document.createElement("div");
            header.className = "h3r-header";

            const titleWrap = document.createElement("div");
            titleWrap.className = "h3r-row";

            const ioBtn = document.createElement("button");
            ioBtn.type = "button";
            ioBtn.className = "h3r-io-btn";
            ioBtn.textContent = "▾ I/O";
            ioBtn.title = "Collapse / Expand Input & Output slots";

            const persistIOState = () => {
                node.__h3rSlotsCollapsed = Boolean(state.io_collapsed);
                node.properties = node.properties || {};
                node.properties[PROP_IO_KEY] = Boolean(state.io_collapsed);
                syncToWidgets();
            };

            const ioCtrl = installCollapsibleIoSlots(node, {
                buttonEl: ioBtn,
                getRoot: () => root,
                getCollapsed: () => Boolean(state.io_collapsed),
                setCollapsed: (v) => { state.io_collapsed = Boolean(v); },
                defaultW: DEFAULT_STATE.nodeSize[0],
                slotPattern: IO_SLOT_PATTERN,
                onAfterChange: (nextColl) => {
                    node.__h3rSlotsCollapsed = Boolean(nextColl);
                    persistIOState();
                },
            });

            const titleEl = document.createElement("span");
            titleEl.className = "h3r-title";
            titleEl.textContent = "H3 Refiner";
            titleWrap.append(ioBtn, titleEl);

            const modeGroup = document.createElement("div");
            modeGroup.className = "h3r-pill-group";
            const modeDefs = [
                ["face_and_hands", "Face + Hands"],
                ["face_only", "Face"],
                ["hands_only", "Hands"],
            ];
            const modeBtns = {};
            const updateModeUI = () => {
                const w = findWidget(node, "target_mode");
                const cur = w ? w.value : "face_and_hands";
                for (const [k, btn] of Object.entries(modeBtns)) {
                    btn.classList.toggle("active", k === cur);
                }
            };
            for (const [val, lbl] of modeDefs) {
                const b = document.createElement("button");
                b.type = "button";
                b.className = "h3r-btn";
                b.textContent = lbl;
                b.onclick = () => {
                    const w = findWidget(node, "target_mode");
                    if (w) w.value = val;
                    updateModeUI();
                };
                modeBtns[val] = b;
                modeGroup.appendChild(b);
            }
            header.append(titleWrap, modeGroup);
            root.appendChild(header);

            // 2. Video source row
            const srcRow = document.createElement("div");
            srcRow.className = "h3r-row";

            const pathInput = document.createElement("input");
            pathInput.className = "h3r-input";
            pathInput.placeholder = "Video path or drop file here";
            pathInput.style.flex = "1";

            const browseBtn = document.createElement("button");
            browseBtn.type = "button";
            browseBtn.className = "h3r-btn";
            browseBtn.textContent = "📁 Browse";

            const filePicker = document.createElement("input");
            filePicker.type = "file";
            filePicker.accept = "video/*";
            filePicker.style.display = "none";

            srcRow.append(pathInput, browseBtn, filePicker);
            root.appendChild(srcRow);

            // 3. Video Preview Stage
            const stage = document.createElement("div");
            stage.className = "h3r-stage";

            const videoEl = document.createElement("video");
            videoEl.className = "h3r-video";
            videoEl.muted = false;
            videoEl.playsInline = true;
            videoEl.style.display = "none";

            const emptyEl = document.createElement("div");
            emptyEl.className = "h3r-empty";
            emptyEl.innerHTML = "Drop video here or click <b>📁 Browse</b>";

            stage.append(videoEl, emptyEl);
            root.appendChild(stage);

            // 4. Range Trimming Bar
            const trimWrap = document.createElement("div");
            trimWrap.className = "h3r-trim-wrap";

            const trimCtrl = document.createElement("div");
            trimCtrl.className = "h3r-row";
            trimCtrl.style.justifyContent = "space-between";

            const playCtrlGroup = document.createElement("div");
            playCtrlGroup.className = "h3r-row";
            playCtrlGroup.style.gap = "3px";

            const markInBtn = document.createElement("button");
            markInBtn.type = "button";
            markInBtn.className = "h3r-btn";
            markInBtn.textContent = "[IN";
            markInBtn.title = "Set trim start (IN) to current frame";
            markInBtn.style.cssText = "padding:3px 5px;color:#7dd3fc;border-color:#2e5a88;font-weight:700;";

            const stepBackBtn = document.createElement("button");
            stepBackBtn.type = "button";
            stepBackBtn.className = "h3r-btn";
            stepBackBtn.textContent = "◀|";
            stepBackBtn.title = "Previous frame (-1f / Shift+Click: -5f)";
            stepBackBtn.style.padding = "3px 5px";

            const playBtn = document.createElement("button");
            playBtn.type = "button";
            playBtn.className = "h3r-btn h3r-play-btn";
            playBtn.textContent = "▶";
            playBtn.title = "Play / Pause within trimmed range";
            playBtn.style.cssText = "min-width:26px;padding:3px 6px;text-align:center;";

            const stepFwdBtn = document.createElement("button");
            stepFwdBtn.type = "button";
            stepFwdBtn.className = "h3r-btn";
            stepFwdBtn.textContent = "|▶";
            stepFwdBtn.title = "Next frame (+1f / Shift+Click: +5f)";
            stepFwdBtn.style.padding = "3px 5px";

            const markOutBtn = document.createElement("button");
            markOutBtn.type = "button";
            markOutBtn.className = "h3r-btn";
            markOutBtn.textContent = "OUT]";
            markOutBtn.title = "Set trim end (OUT) to current frame";
            markOutBtn.style.cssText = "padding:3px 5px;color:#7dd3fc;border-color:#2e5a88;font-weight:700;";

            for (const el of [markInBtn, stepBackBtn, playBtn, stepFwdBtn, markOutBtn]) {
                el.addEventListener("pointerdown", (e) => e.stopPropagation());
                el.addEventListener("mousedown", (e) => e.stopPropagation());
            }
            playCtrlGroup.append(markInBtn, stepBackBtn, playBtn, stepFwdBtn, markOutBtn);

            const rangeInfoEl = document.createElement("span");
            rangeInfoEl.style.cssText = "color:#cbd5e1;font-size:10px;font-variant-numeric:tabular-nums;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;min-width:0;";
            rangeInfoEl.textContent = "All: 0% - 100%";

            const trimRightBtns = document.createElement("div");
            trimRightBtns.className = "h3r-row";
            const allBtn = document.createElement("button");
            allBtn.type = "button";
            allBtn.className = "h3r-btn";
            allBtn.textContent = "All";
            allBtn.title = "Reset trim to full video";

            const snapBtn = document.createElement("button");
            snapBtn.type = "button";
            snapBtn.className = "h3r-btn";
            snapBtn.textContent = "17k+5";
            snapBtn.title = "Auto-snap selected range to MiniMax-H3 17k+5 grid";

            trimRightBtns.append(allBtn, snapBtn);
            trimCtrl.append(playCtrlGroup, rangeInfoEl, trimRightBtns);

            const trimBar = document.createElement("div");
            trimBar.className = "h3r-trim-bar";

            const trimSel = document.createElement("div");
            trimSel.className = "h3r-trim-sel";
            const leftHandle = document.createElement("div");
            leftHandle.className = "h3r-handle";
            const rightHandle = document.createElement("div");
            rightHandle.className = "h3r-handle";
            const playhead = document.createElement("div");
            playhead.className = "h3r-trim-playhead";

            trimBar.append(trimSel, leftHandle, rightHandle, playhead);
            trimWrap.append(trimCtrl, trimBar);
            root.appendChild(trimWrap);

            const updateTrimVisuals = () => {
                const s = Math.max(0, Math.min(state.trim_start, state.trim_end - 0.01));
                const e = Math.min(1, Math.max(state.trim_end, s + 0.01));
                state.trim_start = s;
                state.trim_end = e;
                state.range_mode = (s <= 0.001 && e >= 0.999) ? "all" : "trim";

                trimSel.style.left = `${s * 100}%`;
                trimSel.style.width = `${(e - s) * 100}%`;
                leftHandle.style.left = `clamp(0px, calc(${s * 100}% - 6px), calc(100% - 12px))`;
                rightHandle.style.left = `clamp(0px, calc(${e * 100}% - 6px), calc(100% - 12px))`;

                const dur = Number.isFinite(videoEl.duration) ? videoEl.duration : 0;
                const modeTag = state.range_mode === "all" ? "All" : "Trim";
                if (dur > 0) {
                    const cur = Math.max(0, Math.min(dur, videoEl.currentTime || 0));
                    const curF = Math.round(cur * 24);
                    const t0 = s * dur;
                    const t1 = e * dur;
                    rangeInfoEl.textContent = `${fmtSec(cur)} (#${curF}) | ${modeTag}: ${fmtSec(t0)}-${fmtSec(t1)}`;
                } else {
                    rangeInfoEl.textContent = `${modeTag}: ${(s * 100).toFixed(0)}% - ${(e * 100).toFixed(0)}%`;
                }
                allBtn.classList.toggle("active", state.range_mode === "all");
                snapBtn.classList.toggle("active", !!state.snap_grid);
                syncToWidgets();
            };

            let scannedFaces = [];
            let lastScanId = "";
            let renderFaceStripFn = () => {};

            const loadPreviewVideo = (p, resetFacePick = false) => {
                const nextPath = p || "";
                const changed = nextPath !== state.video_path;
                state.video_path = nextPath;
                pathInput.value = state.video_path;
                if (resetFacePick && changed) {
                    state.target_face = null;
                    scannedFaces = [];
                    lastScanId = "";
                    renderFaceStripFn();
                }
                if (state.video_path) {
                    videoEl.src = `/h3_refiner/preview?path=${encodeURIComponent(state.video_path)}&t=${Date.now()}`;
                    videoEl.style.display = "block";
                    emptyEl.style.display = "none";
                } else {
                    videoEl.removeAttribute("src");
                    videoEl.style.display = "none";
                    emptyEl.style.display = "block";
                }
                syncToWidgets();
            };

            const uploadFile = async (file) => {
                if (!file) return;
                const fd = new FormData();
                fd.append("file", file, file.name);
                const resp = await fetch("/h3_refiner/upload", { method: "POST", body: fd });
                const data = await resp.json();
                if (data.path) loadPreviewVideo(data.path, true);
            };

            browseBtn.onclick = () => filePicker.click();
            filePicker.onchange = () => {
                if (filePicker.files && filePicker.files[0]) uploadFile(filePicker.files[0]);
            };
            pathInput.onchange = () => loadPreviewVideo(pathInput.value.trim(), true);

            stage.ondragover = (e) => { e.preventDefault(); stage.style.borderColor = "#60a5fa"; };
            stage.ondragleave = () => { stage.style.borderColor = "#262c3a"; };
            stage.ondrop = (e) => {
                e.preventDefault();
                stage.style.borderColor = "#262c3a";
                if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0]) {
                    uploadFile(e.dataTransfer.files[0]);
                }
            };

            const updateRefinerPlayheadReadout = (timeOverride = null) => {
                const dur = Number.isFinite(videoEl.duration) ? videoEl.duration : 0;
                if (dur <= 0) return;
                const cur = Math.max(0, Math.min(dur, timeOverride !== null ? timeOverride : (videoEl.currentTime || 0)));
                const frac = cur / dur;
                const curF = Math.round(cur * 24);
                playhead.style.left = `${Math.max(0, Math.min(1, frac)) * 100}%`;
                const modeTag = state.range_mode === "all" ? "All" : "Trim";
                const t0 = state.trim_start * dur;
                const t1 = state.trim_end * dur;
                rangeInfoEl.textContent = `${fmtSec(cur)} (#${curF}) | ${modeTag}: ${fmtSec(t0)}-${fmtSec(t1)}`;
            };

            playBtn.onclick = () => {
                if (!videoEl.src) return;
                if (videoEl.paused) {
                    const dur = videoEl.duration || 0;
                    if (dur > 0) {
                        const t0 = state.trim_start * dur;
                        const t1 = state.trim_end * dur;
                        if (videoEl.currentTime < t0 || videoEl.currentTime >= t1) videoEl.currentTime = t0;
                    }
                    videoEl.play();
                    playBtn.textContent = "⏸";
                } else {
                    videoEl.pause();
                    playBtn.textContent = "▶";
                }
            };

            const stepRefinerFrame = (deltaFrames) => {
                if (!videoEl.src) return;
                const dur = Number.isFinite(videoEl.duration) ? videoEl.duration : 0;
                if (dur <= 0) return;
                if (!videoEl.paused) {
                    videoEl.pause();
                }
                const fps = 24;
                const maxF = Math.max(0, Math.round(dur * fps));
                const curF = Math.round((videoEl.currentTime || 0) * fps);
                const nextF = Math.max(0, Math.min(maxF, curF + deltaFrames));
                const nextT = nextF <= 0 ? 0 : Math.max(0, Math.min(dur, nextF / fps + 1e-4));
                videoEl.currentTime = nextT;
                updateRefinerPlayheadReadout(nextT);
            };

            stepBackBtn.onclick = (e) => {
                e.stopPropagation();
                stepRefinerFrame(e.shiftKey ? -5 : -1);
            };
            stepFwdBtn.onclick = (e) => {
                e.stopPropagation();
                stepRefinerFrame(e.shiftKey ? 5 : 1);
            };
            markInBtn.onclick = (e) => {
                e.stopPropagation();
                const dur = Number.isFinite(videoEl.duration) ? videoEl.duration : 0;
                if (dur <= 0) return;
                const minGap = Math.max(0.01, 1 / Math.max(1, Math.round(dur * 24)));
                const frac = Math.max(0, Math.min(1, (videoEl.currentTime || 0) / dur));
                state.trim_start = Math.max(0, Math.min(frac, state.trim_end - minGap));
                updateTrimVisuals();
                updateRefinerPlayheadReadout();
            };
            markOutBtn.onclick = (e) => {
                e.stopPropagation();
                const dur = Number.isFinite(videoEl.duration) ? videoEl.duration : 0;
                if (dur <= 0) return;
                const minGap = Math.max(0.01, 1 / Math.max(1, Math.round(dur * 24)));
                const frac = Math.max(0, Math.min(1, (videoEl.currentTime || 0) / dur));
                state.trim_end = Math.min(1, Math.max(frac, state.trim_start + minGap));
                updateTrimVisuals();
                updateRefinerPlayheadReadout();
            };

            videoEl.onloadedmetadata = () => {
                updateTrimVisuals();
                updateRefinerPlayheadReadout();
            };
            videoEl.ontimeupdate = () => {
                const dur = videoEl.duration || 0;
                if (dur > 0) {
                    const frac = videoEl.currentTime / dur;
                    if (!videoEl.paused && frac >= state.trim_end) videoEl.currentTime = state.trim_start * dur;
                    updateRefinerPlayheadReadout();
                }
            };
            videoEl.onseeked = () => updateRefinerPlayheadReadout();
            videoEl.onpause = () => { playBtn.textContent = "▶"; };

            allBtn.onclick = () => { state.trim_start = 0.0; state.trim_end = 1.0; updateTrimVisuals(); };
            snapBtn.onclick = () => { state.snap_grid = !state.snap_grid; updateTrimVisuals(); };

            let trimDragging = null;
            let trimCaptureEl = null;
            let trimPointerId = null;
            const onTrimMove = (e) => {
                if (!trimDragging) return;
                e.stopPropagation();
                e.preventDefault();
                const rect = trimBar.getBoundingClientRect();
                const frac = Math.max(0, Math.min(1, (e.clientX - rect.left) / Math.max(rect.width, 1)));
                if (trimDragging === "left") {
                    state.trim_start = Math.min(frac, state.trim_end - 0.02);
                    if (videoEl.duration) videoEl.currentTime = state.trim_start * videoEl.duration;
                } else if (trimDragging === "right") {
                    state.trim_end = Math.max(frac, state.trim_start + 0.02);
                    if (videoEl.duration) videoEl.currentTime = state.trim_end * videoEl.duration;
                }
                updateTrimVisuals();
            };
            const onTrimUp = () => {
                if (trimCaptureEl && trimPointerId != null) {
                    try { trimCaptureEl.releasePointerCapture(trimPointerId); } catch {}
                }
                trimDragging = null;
                trimCaptureEl = null;
                trimPointerId = null;
                if (document.documentElement?.style) document.documentElement.style.cursor = "";
                window.removeEventListener("pointermove", onTrimMove, true);
                window.removeEventListener("pointerup", onTrimUp, true);
                window.removeEventListener("pointercancel", onTrimUp, true);
                window.removeEventListener("mousemove", onTrimMove, true);
                window.removeEventListener("mouseup", onTrimUp, true);
            };
            const startTrimDrag = (side, el, e) => {
                if (e.button != null && e.button !== 0) return;
                e.stopPropagation();
                e.preventDefault();
                trimDragging = side;
                trimCaptureEl = el;
                trimPointerId = e.pointerId ?? null;
                if (el && e.pointerId != null) {
                    try { el.setPointerCapture(e.pointerId); } catch {}
                }
                if (document.documentElement?.style) document.documentElement.style.cursor = "ew-resize";
                window.addEventListener("pointermove", onTrimMove, true);
                window.addEventListener("pointerup", onTrimUp, true);
                window.addEventListener("pointercancel", onTrimUp, true);
                window.addEventListener("mousemove", onTrimMove, true);
                window.addEventListener("mouseup", onTrimUp, true);
            };
            const stopCanvasMouse = (e) => { e.stopPropagation(); };
            leftHandle.addEventListener("mousedown", stopCanvasMouse);
            rightHandle.addEventListener("mousedown", stopCanvasMouse);
            trimBar.addEventListener("mousedown", stopCanvasMouse);
            leftHandle.addEventListener("pointerdown", (e) => startTrimDrag("left", leftHandle, e));
            rightHandle.addEventListener("pointerdown", (e) => startTrimDrag("right", rightHandle, e));
            trimBar.addEventListener("pointerdown", (e) => {
                if (e.target === leftHandle || e.target === rightHandle) return;
                e.stopPropagation();
                e.preventDefault();
                const rect = trimBar.getBoundingClientRect();
                const frac = Math.max(0, Math.min(1, (e.clientX - rect.left) / Math.max(rect.width, 1)));
                if (e.shiftKey) {
                    const dL = Math.abs(frac - state.trim_start);
                    const dR = Math.abs(frac - state.trim_end);
                    if (dL <= dR) {
                        state.trim_start = Math.min(frac, state.trim_end - 0.02);
                    } else {
                        state.trim_end = Math.max(frac, state.trim_start + 0.02);
                    }
                    updateTrimVisuals();
                }
                if (videoEl.duration) videoEl.currentTime = frac * videoEl.duration;
                playhead.style.left = `${frac * 100}%`;
            });

            // 5. Settings Tabs (Cleaned up to 2 focused tabs)
            const tabContainer = document.createElement("div");
            tabContainer.className = "h3r-tab-container";

            const tabsBar = document.createElement("div");
            tabsBar.className = "h3r-tabs";
            const tabDefs = [
                ["refine", "Models & Refine"],
                ["sampler", "Prompts & Sampler"],
            ];
            const tabBtns = {};
            const tabPanels = {};

            const switchTab = (key) => {
                const effKey = tabPanels[key] ? key : "refine";
                state.active_tab = effKey;
                for (const [k, btn] of Object.entries(tabBtns)) {
                    btn.classList.toggle("active", k === effKey);
                }
                for (const [k, p] of Object.entries(tabPanels)) {
                    p.style.display = k === effKey ? "flex" : "none";
                }
                syncToWidgets();
            };

            for (const [k, lbl] of tabDefs) {
                const b = document.createElement("button");
                b.type = "button";
                b.className = "h3r-tab";
                b.textContent = lbl;
                b.onclick = () => switchTab(k);
                tabBtns[k] = b;
                tabsBar.appendChild(b);
            }
            tabContainer.appendChild(tabsBar);
            root.appendChild(tabContainer);

            // Control Builders
            const makeSelectField = (label, options, getVal, setVal) => {
                const wrap = document.createElement("div");
                wrap.className = "h3r-field";
                const lbl = document.createElement("div");
                lbl.className = "h3r-label";
                lbl.textContent = label;
                const sel = document.createElement("select");
                sel.className = "h3r-select";
                for (const opt of options) {
                    const o = document.createElement("option");
                    o.value = opt;
                    o.textContent = opt;
                    sel.appendChild(o);
                }
                sel.value = getVal();
                sel.onchange = () => { setVal(sel.value); syncToWidgets(); };
                wrap.append(lbl, sel);
                return { wrap, el: sel };
            };

            const getStepDecimals = (stepVal) => {
                const s = String(stepVal ?? "1");
                const idx = s.indexOf(".");
                return idx < 0 ? 0 : Math.min(6, s.length - idx - 1);
            };

            const snapNum = (val, minV, maxV, stepV) => {
                const clamped = Math.min(maxV, Math.max(minV, val));
                const steps = Math.round((clamped - minV) / stepV);
                const snapped = Math.min(maxV, Math.max(minV, minV + steps * stepV));
                const dec = getStepDecimals(stepV);
                return dec > 0 ? Number(snapped.toFixed(dec)) : Math.round(snapped);
            };

            const makeNumField = (label, min, max, step, getVal, setVal, pxPerStep = 6) => {
                const wrap = document.createElement("div");
                wrap.className = "h3r-field";
                const lbl = document.createElement("div");
                lbl.className = "h3r-label";
                lbl.textContent = label;

                const dec = getStepDecimals(step);
                const fmtVal = (v) => {
                    const n = Number(v);
                    const safe = Number.isFinite(n) ? n : min;
                    return dec > 0 ? safe.toFixed(dec) : String(Math.round(safe));
                };

                const box = document.createElement("div");
                box.className = "h3r-num-box";
                box.title = "Drag horizontally to scrub (Shift = 5x), or click to type";

                const inp = document.createElement("input");
                inp.type = "text";
                inp.inputMode = dec > 0 ? "decimal" : "numeric";
                inp.className = "h3r-num-input";
                inp.value = fmtVal(getVal());

                const commitVal = (raw) => {
                    const parsed = dec > 0 ? parseFloat(raw) : parseInt(raw, 10);
                    if (!Number.isFinite(parsed)) { inp.value = fmtVal(getVal()); return; }
                    const next = snapNum(parsed, min, max, step);
                    inp.value = fmtVal(next);
                    setVal(next);
                    syncToWidgets();
                };
                inp.onchange = () => commitVal(inp.value);

                const stepCol = document.createElement("div");
                stepCol.className = "h3r-step-col";
                const upBtn = document.createElement("button");
                upBtn.type = "button";
                upBtn.className = "h3r-step-btn";
                upBtn.textContent = "△";
                upBtn.title = "Increase (Shift = 5x)";
                const downBtn = document.createElement("button");
                downBtn.type = "button";
                downBtn.className = "h3r-step-btn";
                downBtn.textContent = "▽";
                downBtn.title = "Decrease (Shift = 5x)";

                const bump = (dir, ev) => {
                    ev.stopPropagation();
                    ev.preventDefault();
                    const cur = Number(inp.value);
                    const base = Number.isFinite(cur) ? cur : min;
                    commitVal(base + dir * step * (ev.shiftKey ? 5 : 1));
                };
                upBtn.addEventListener("pointerdown", (e) => e.stopPropagation());
                downBtn.addEventListener("pointerdown", (e) => e.stopPropagation());
                upBtn.addEventListener("click", (e) => bump(1, e));
                downBtn.addEventListener("click", (e) => bump(-1, e));
                stepCol.append(upBtn, downBtn);

                box.addEventListener("pointerdown", (e) => {
                    if (e.button !== 0 || stepCol.contains(e.target)) return;
                    e.stopPropagation();
                    const startX = e.clientX;
                    const curNum = Number(inp.value);
                    const originVal = Number.isFinite(curNum) ? curNum : min;
                    let dragging = false;
                    let lastVal = originVal;
                    const origSelect = document.body?.style?.userSelect;

                    const onMove = (ev) => {
                        const dx = ev.clientX - startX;
                        if (!dragging) {
                            if (Math.abs(dx) < 4) return;
                            dragging = true;
                            try { box.setPointerCapture(e.pointerId); } catch {}
                            if (document.body?.style) document.body.style.userSelect = "none";
                            if (document.documentElement?.style) document.documentElement.style.cursor = "ew-resize";
                            if (document.activeElement === inp) inp.blur();
                        }
                        ev.stopPropagation();
                        ev.preventDefault();
                        const next = snapNum(originVal + (dx / pxPerStep) * (ev.shiftKey ? 5 : 1) * step, min, max, step);
                        if (next !== lastVal) {
                            lastVal = next;
                            inp.value = fmtVal(next);
                            setVal(next);
                        }
                    };

                    const cleanup = (ev) => {
                        if (dragging) {
                            try { if (ev?.pointerId != null) box.releasePointerCapture(ev.pointerId); } catch {}
                            if (document.body?.style) document.body.style.userSelect = origSelect || "";
                            if (document.documentElement?.style) document.documentElement.style.cursor = "";
                            syncToWidgets();
                        }
                        window.removeEventListener("pointermove", onMove, true);
                        window.removeEventListener("pointerup", cleanup, true);
                        window.removeEventListener("pointercancel", cleanup, true);
                    };

                    window.addEventListener("pointermove", onMove, true);
                    window.addEventListener("pointerup", cleanup, true);
                    window.addEventListener("pointercancel", cleanup, true);
                });

                box.append(inp, stepCol);
                wrap.append(lbl, box);
                return { wrap, el: inp, setDisplay: (v) => { inp.value = fmtVal(v); } };
            };

            // ---- TAB 1: Models & Refine ----
            const pRefine = document.createElement("div");
            pRefine.className = "h3r-panel";

            const wFaceDet = findWidget(node, "face_detector");
            const wHandDet = findWidget(node, "hand_detector");
            const wSamName = findWidget(node, "sam_model_name");
            const wFaceCanvas = findWidget(node, "face_canvas_size");
            const wHandCanvas = findWidget(node, "hand_canvas_size");
            const wFaceDen = findWidget(node, "face_denoise");
            const wHandDen = findWidget(node, "hand_denoise");

            // Target Face Scanner Box
            const faceBox = document.createElement("div");
            faceBox.className = "h3r-face-box";

            const faceHdr = document.createElement("div");
            faceHdr.className = "h3r-face-hdr";
            const faceTitle = document.createElement("span");
            faceTitle.className = "h3r-label";
            faceTitle.textContent = "Target Face (Full-Video Scan)";

            const faceHdrRight = document.createElement("div");
            faceHdrRight.className = "h3r-row";
            const faceStatus = document.createElement("span");
            faceStatus.className = "h3r-face-status";
            faceStatus.textContent = "Auto (Largest)";

            const scanFaceBtn = document.createElement("button");
            scanFaceBtn.type = "button";
            scanFaceBtn.className = "h3r-btn";
            scanFaceBtn.textContent = "🔍 Scan Faces";
            scanFaceBtn.title = "Scan all frames of the video to list and pick a target face";

            faceHdrRight.append(faceStatus, scanFaceBtn);
            faceHdr.append(faceTitle, faceHdrRight);

            const faceStrip = document.createElement("div");
            faceStrip.className = "h3r-face-strip";

            const renderFaceStrip = () => {
                faceStrip.innerHTML = "";
                const curId = state.target_face?.id || "auto";

                const autoCard = document.createElement("div");
                autoCard.className = "h3r-face-card" + (curId === "auto" ? " active" : "");
                autoCard.innerHTML = `<div style="width:44px;height:44px;border-radius:4px;background:#1a2234;display:flex;align-items:center;justify-content:center;font-size:15px;color:#93c5fd;">★</div><div class="h3r-face-meta">Auto</div><div class="h3r-face-sub">Largest</div>`;
                autoCard.onclick = () => {
                    state.target_face = null;
                    renderFaceStrip();
                    syncToWidgets();
                };
                faceStrip.appendChild(autoCard);

                const listToShow = scannedFaces.length > 0
                    ? scannedFaces
                    : (state.target_face && state.target_face.id && state.target_face.id !== "auto" ? [state.target_face] : []);

                for (const fc of listToShow) {
                    const card = document.createElement("div");
                    const isSel = curId === fc.id;
                    card.className = "h3r-face-card" + (isSel ? " active" : "");
                    const imgHtml = fc.thumb
                        ? `<img class="h3r-face-thumb" src="data:image/jpeg;base64,${fc.thumb}" />`
                        : `<div class="h3r-face-thumb" style="display:flex;align-items:center;justify-content:center;color:#94a3b8;">${fc.label || "#"}</div>`;
                    const rangeText = (fc.first_sec != null && fc.last_sec != null)
                        ? `${Number(fc.first_sec).toFixed(1)}-${Number(fc.last_sec).toFixed(1)}s`
                        : "Saved";
                    const warnClass = fc.in_range === false ? " warn" : "";
                    const subText = fc.in_range === false ? "Out of trim" : rangeText;
                    card.title = `${fc.label || fc.id}: ${rangeText} (${fc.count || "?"} frames across full video)`;
                    card.innerHTML = `${imgHtml}<div class="h3r-face-meta">${fc.label || fc.id}</div><div class="h3r-face-sub${warnClass}">${subText}</div>`;
                    card.onclick = () => {
                        state.target_face = {
                            id: fc.id,
                            label: fc.label || fc.id,
                            scan_id: lastScanId || fc.scan_id || "",
                            best_frame: fc.best_frame,
                            norm_box: fc.norm_box,
                            thumb: fc.thumb || "",
                            first_sec: fc.first_sec,
                            last_sec: fc.last_sec,
                            in_range: fc.in_range,
                        };
                        renderFaceStrip();
                        syncToWidgets();
                    };
                    faceStrip.appendChild(card);
                }

                if (curId === "auto") {
                    faceStatus.textContent = scannedFaces.length > 0 ? `Auto (${scannedFaces.length} found)` : "Auto (Largest)";
                } else {
                    faceStatus.textContent = `Target: ${state.target_face?.label || curId}`;
                }
            };
            renderFaceStripFn = renderFaceStrip;

            scanFaceBtn.onclick = async () => {
                scanFaceBtn.disabled = true;
                scanFaceBtn.textContent = "⏳ Scanning...";
                faceStatus.textContent = "Scanning all frames...";
                try {
                    const resp = await fetch("/h3_refiner/scan_faces", {
                        method: "POST",
                        headers: { "Content-Type": "application/json" },
                        body: JSON.stringify({
                            node_id: String(node.id),
                            video_path: state.video_path || "",
                            face_detector: wFaceDet?.value || "face_yolov8m.pt",
                            confidence: state.confidence ?? 0.35,
                            range_mode: state.range_mode || "all",
                            trim_start: state.trim_start ?? 0.0,
                            trim_end: state.trim_end ?? 1.0,
                        }),
                    });
                    const data = await resp.json();
                    if (data.error) {
                        faceStatus.textContent = `Error: ${data.error}`;
                    } else {
                        lastScanId = data.scan_id || "";
                        scannedFaces = Array.isArray(data.faces) ? data.faces : [];
                        if (state.target_face && !scannedFaces.some((f) => f.id === state.target_face.id)) {
                            state.target_face = null;
                        }
                        renderFaceStrip();
                        if (scannedFaces.length === 0) faceStatus.textContent = "No faces detected";
                    }
                } catch (err) {
                    faceStatus.textContent = `Scan failed: ${err.message || err}`;
                } finally {
                    scanFaceBtn.disabled = false;
                    scanFaceBtn.textContent = "🔍 Scan Faces";
                }
            };

            faceBox.append(faceHdr, faceStrip);

            const g1 = document.createElement("div");
            g1.className = "h3r-grid";

            const fFaceDet = makeSelectField(
                "Face Detector",
                (wFaceDet?.options?.values) || ["face_yolov8m.pt"],
                () => wFaceDet?.value || "",
                (v) => { if (wFaceDet) wFaceDet.value = v; }
            );
            const fHandDet = makeSelectField(
                "Hand Detector",
                (wHandDet?.options?.values) || ["hand_yolov8s.pt"],
                () => wHandDet?.value || "",
                (v) => { if (wHandDet) wHandDet.value = v; }
            );
            const fSamModel = makeSelectField(
                "SAM Model (models/sams or Ultralytics)",
                (wSamName?.options?.values) || ["none", "sam2.1_b.pt", "sam2.1_s.pt", "mobile_sam.pt"],
                () => wSamName?.value || "sam2.1_b.pt",
                (v) => { if (wSamName) wSamName.value = v; }
            );
            fSamModel.wrap.style.gridColumn = "1 / -1";

            const fFaceCanvas = makeSelectField(
                "Face Canvas",
                (wFaceCanvas?.options?.values) || ["512", "768", "auto_capped_768"],
                () => wFaceCanvas?.value || "512",
                (v) => { if (wFaceCanvas) wFaceCanvas.value = v; }
            );
            const fHandCanvas = makeSelectField(
                "Hand Canvas",
                (wHandCanvas?.options?.values) || ["512", "768", "auto_capped_768"],
                () => wHandCanvas?.value || "768",
                (v) => { if (wHandCanvas) wHandCanvas.value = v; }
            );
            const fFaceDen = makeNumField("Face Denoise", 0, 1, 0.01, () => wFaceDen?.value ?? 0.20, (v) => { if (wFaceDen) wFaceDen.value = v; }, 4);
            const fHandDen = makeNumField("Hand Denoise", 0, 1, 0.01, () => wHandDen?.value ?? 0.22, (v) => { if (wHandDen) wHandDen.value = v; }, 4);
            const fConf = makeNumField("Detect Confidence", 0.05, 0.95, 0.05, () => state.confidence, (v) => { state.confidence = v; });
            const fFeather = makeNumField("Mask Feather (px)", 0, 32, 2, () => state.feather, (v) => { state.feather = v; });

            g1.append(
                fFaceDet.wrap, fHandDet.wrap,
                fSamModel.wrap,
                fFaceCanvas.wrap, fHandCanvas.wrap,
                fFaceDen.wrap, fHandDen.wrap,
                fConf.wrap, fFeather.wrap
            );

            pRefine.append(faceBox, g1);
            tabPanels.refine = pRefine;

            // ---- TAB 2: Prompts & Sampler ----
            const pSampler = document.createElement("div");
            pSampler.className = "h3r-panel";

            const wFacePrompt = findWidget(node, "face_prompt");
            const wHandPrompt = findWidget(node, "hand_prompt");
            const wSteps = findWidget(node, "steps");
            const wSamp = findWidget(node, "sampler_name");
            const wSched = findWidget(node, "scheduler");
            const wSeed = findWidget(node, "seed");

            const fpField = document.createElement("div");
            fpField.className = "h3r-field";
            const fpLbl = document.createElement("div");
            fpLbl.className = "h3r-label";
            fpLbl.textContent = "Face Prompt";
            const fpTa = document.createElement("textarea");
            fpTa.className = "h3r-textarea";
            fpTa.value = wFacePrompt?.value || "";
            fpTa.oninput = () => { if (wFacePrompt) wFacePrompt.value = fpTa.value; };
            fpField.append(fpLbl, fpTa);

            const hpField = document.createElement("div");
            hpField.className = "h3r-field";
            const hpLbl = document.createElement("div");
            hpLbl.className = "h3r-label";
            hpLbl.textContent = "Hand Prompt";
            const hpTa = document.createElement("textarea");
            hpTa.className = "h3r-textarea";
            hpTa.value = wHandPrompt?.value || "";
            hpTa.oninput = () => { if (wHandPrompt) wHandPrompt.value = hpTa.value; };
            hpField.append(hpLbl, hpTa);

            const g2 = document.createElement("div");
            g2.className = "h3r-grid";

            const fSteps = makeNumField("Steps", 1, 50, 1, () => wSteps?.value ?? 4, (v) => { if (wSteps) wSteps.value = v; }, 10);
            const fCompTile = makeSelectField(
                "Compare Tile (px)",
                ["192", "256", "320", "384"],
                () => String(state.compare_tile_size),
                (v) => { state.compare_tile_size = parseInt(v, 10) || 256; }
            );
            const fSamp = makeSelectField("Sampler", (wSamp?.options?.values) || ["res_multistep"], () => wSamp?.value || "res_multistep", (v) => { if (wSamp) wSamp.value = v; });
            const fSched = makeSelectField("Scheduler", (wSched?.options?.values) || ["simple"], () => wSched?.value || "simple", (v) => { if (wSched) wSched.value = v; });

            const randomSeedVal = () => Math.floor(100000000 + Math.random() * 2047483647);

            const seedWrap = document.createElement("div");
            seedWrap.className = "h3r-field";
            seedWrap.style.gridColumn = "1 / -1";
            const seedLbl = document.createElement("div");
            seedLbl.className = "h3r-label";
            seedLbl.textContent = "Seed";
            const seedRow = document.createElement("div");
            seedRow.className = "h3r-row";
            seedRow.style.gap = "4px";

            const seedInp = document.createElement("input");
            seedInp.type = "text";
            seedInp.inputMode = "numeric";
            seedInp.className = "h3r-seed-inp";
            seedInp.value = String(Math.max(0, Math.floor(Number(wSeed?.value ?? 0))));
            seedInp.addEventListener("change", () => {
                const v = Math.max(0, Math.floor(Number(seedInp.value) || 0));
                seedInp.value = String(v);
                if (wSeed) wSeed.value = v;
                syncToWidgets();
            });

            const seedShuffleBtn = document.createElement("button");
            seedShuffleBtn.type = "button";
            seedShuffleBtn.className = "h3r-seed-icon-btn";
            seedShuffleBtn.innerHTML = `<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><polyline points="16 3 21 3 21 8"/><line x1="4" y1="20" x2="21" y2="3"/><polyline points="21 16 21 21 16 21"/><line x1="15" y1="15" x2="21" y2="21"/><line x1="4" y1="4" x2="9" y2="9"/></svg>`;

            const updateSeedBtn = () => {
                const isRand = (state.seed_mode || "randomize") !== "fixed";
                state.seed_mode = isRand ? "randomize" : "fixed";
                const wCtrl = findWidget(node, "control_after_generate");
                if (wCtrl) wCtrl.value = "fixed";
                seedShuffleBtn.classList.toggle("active", isRand);
                seedShuffleBtn.title = isRand
                    ? "Auto-randomize ON (click to fix seed, Shift+click to roll now)"
                    : "Seed Fixed (click to enable auto-randomize, Shift+click to roll now)";
            };

            seedShuffleBtn.addEventListener("pointerdown", (e) => e.stopPropagation());
            seedShuffleBtn.addEventListener("click", (e) => {
                e.stopPropagation();
                if (e.shiftKey) {
                    const rolled = randomSeedVal();
                    if (wSeed) wSeed.value = rolled;
                    seedInp.value = String(rolled);
                } else {
                    const nextMode = (state.seed_mode || "randomize") === "randomize" ? "fixed" : "randomize";
                    state.seed_mode = nextMode;
                    if (nextMode === "randomize") {
                        const rolled = randomSeedVal();
                        if (wSeed) wSeed.value = rolled;
                        seedInp.value = String(rolled);
                    }
                }
                updateSeedBtn();
                syncToWidgets();
            });
            updateSeedBtn();

            seedRow.append(seedInp, seedShuffleBtn);
            seedWrap.append(seedLbl, seedRow);

            g2.append(fSteps.wrap, fCompTile.wrap, fSamp.wrap, fSched.wrap, seedWrap);
            pSampler.append(fpField, hpField, g2);
            tabPanels.sampler = pSampler;

            tabContainer.append(pRefine, pSampler);

            // 6. Progress Bar
            const progWrap = document.createElement("div");
            progWrap.className = "h3r-progress-wrap";
            const progText = document.createElement("div");
            progText.className = "h3r-progress-text";
            const progStage = document.createElement("span");
            progStage.textContent = "Ready";
            const progPct = document.createElement("span");
            progPct.textContent = "0%";
            progText.append(progStage, progPct);

            const progTrack = document.createElement("div");
            progTrack.className = "h3r-progress-track";
            const progFill = document.createElement("div");
            progFill.className = "h3r-progress-fill";
            progTrack.appendChild(progFill);
            progWrap.append(progText, progTrack);
            root.appendChild(progWrap);

            // Attach DOM widget (Nodes 1.0 + Nodes 2.0 compatible)
            const MIN_DOM_H = 380;
            const MIN_DOM_W = 390;
            const domW = node.addDOMWidget("h3_refiner_ui", "H3_REFINER_UI", root, {
                serialize: false,
                hideOnZoom: false,
            });
            domW.computeSize = (width) => [Math.max(MIN_DOM_W, Number(width) || MIN_DOM_W), MIN_DOM_H];
            domW.computeLayoutSize = () => ({
                minHeight: MIN_DOM_H,
                maxHeight: undefined,
                minWidth: MIN_DOM_W,
                maxWidth: undefined,
            });
            const origDraw = domW.draw;
            if (typeof origDraw === "function") {
                domW.draw = function (ctx, targetNode, widgetWidth, y, widgetHeight) {
                    if (isVueNodesMode()) return origDraw.apply(this, arguments);
                    const nodeH = isSizePair(targetNode?.size) ? Number(targetNode.size[1]) : 0;
                    const yNum = Number.isFinite(Number(y)) ? Number(y) : 0;
                    const availH = nodeH > 0
                        ? Math.max(MIN_DOM_H, Math.round(nodeH - Math.max(0, yNum) - 10))
                        : Math.max(MIN_DOM_H, Math.round(Number(widgetHeight) || MIN_DOM_H));
                    this.computedHeight = availH;
                    return origDraw.call(this, ctx, targetNode, widgetWidth, yNum, availH);
                };
            }

            node.setSize([...DEFAULT_STATE.nodeSize]);

            // Lifecycle Hooks
            const origOnResize = node.onResize;
            node.onResize = function (size) {
                if (origOnResize) origOnResize.apply(this, arguments);
                if (isSizePair(size)) {
                    state.nodeSize = [Math.max(380, Math.round(Number(size[0]))), Math.max(460, Math.round(Number(size[1])))];
                    syncToWidgets();
                    ioCtrl.refreshCanvasIfCollapsed();
                }
            };

            const origOnAdded = node.onAdded;
            node.onAdded = function () {
                if (origOnAdded) origOnAdded.apply(this, arguments);
                removeStrayWidgetSlots(node);
                if (typeof node.properties?.[PROP_IO_KEY] === "boolean") {
                    state.io_collapsed = node.properties[PROP_IO_KEY];
                    node.__h3rSlotsCollapsed = state.io_collapsed;
                } else if (typeof node.__h3rSlotsCollapsed === "boolean") {
                    state.io_collapsed = node.__h3rSlotsCollapsed;
                }
                ioCtrl.applyCollapse(true);
            };

            const origOnConn = node.onConnectionsChange;
            node.onConnectionsChange = function () {
                if (origOnConn) origOnConn.apply(this, arguments);
                ioCtrl.updateButtonLabel();
            };

            const onProgress = (ev) => {
                const d = ev.detail || {};
                if (d.node_id && String(d.node_id) !== String(node.id)) return;
                const p = Math.round((d.progress || 0) * 100);
                progStage.textContent = d.stage || "Running...";
                progPct.textContent = `${p}%`;
                progFill.style.width = `${p}%`;
                if (p >= 100 && (state.seed_mode || "randomize") === "randomize" && wSeed) {
                    const nextSeed = randomSeedVal();
                    wSeed.value = nextSeed;
                    seedInp.value = String(nextSeed);
                }
            };
            const onScanProgress = (ev) => {
                const d = ev.detail || {};
                if (d.node_id && String(d.node_id) !== String(node.id)) return;
                if (d.stage) faceStatus.textContent = d.stage;
            };
            api.addEventListener("h3_refiner/progress", onProgress);
            api.addEventListener("h3_refiner/scan_progress", onScanProgress);

            const origOnRemoved = node.onRemoved;
            node.onRemoved = function () {
                onTrimUp();
                ioCtrl.cleanup();
                try {
                    videoEl.pause();
                    videoEl.removeAttribute("src");
                    videoEl.load();
                } catch {}
                api.removeEventListener("h3_refiner/progress", onProgress);
                api.removeEventListener("h3_refiner/scan_progress", onScanProgress);
                if (origOnRemoved) origOnRemoved.apply(this, arguments);
            };

            const origSerialize = node.onSerialize;
            node.onSerialize = function (o) {
                sanitizeNullProps(node);
                node.properties = node.properties || {};
                node.properties[PROP_IO_KEY] = Boolean(state.io_collapsed);
                if (origSerialize) origSerialize.apply(this, arguments);
                syncToWidgets();
                const sz = isSizePair(node.size) ? [Math.round(Number(node.size[0])), Math.round(Number(node.size[1]))] : [...state.nodeSize];
                o.h3rSavedState = { ...state, io_collapsed: Boolean(state.io_collapsed), nodeSize: sz };
            };

            const origConfigure = node.onConfigure;
            node.onConfigure = function (o) {
                if (origConfigure) origConfigure.apply(this, arguments);
                sanitizeNullProps(node);
                for (const nm of RAW_WIDGET_NAMES) {
                    hideWidget(node, findWidget(node, nm));
                }
                removeStrayWidgetSlots(node);

                let restored = null;
                const wState = findWidget(node, "ui_state");
                if (wState && typeof wState.value === "string" && wState.value.trim()) {
                    try { restored = JSON.parse(wState.value); } catch (_) {}
                }
                if (!restored && o?.h3rSavedState && typeof o.h3rSavedState === "object") {
                    restored = o.h3rSavedState;
                }
                if (!restored && o?.widgets_values) {
                    for (const val of o.widgets_values) {
                        if (typeof val === "string" && val.includes('"io_collapsed"')) {
                            try { restored = JSON.parse(val); break; } catch (_) {}
                        }
                    }
                }
                if (restored && typeof restored === "object") {
                    Object.assign(state, DEFAULT_STATE, restored);
                    if (isSizePair(restored.nodeSize)) {
                        node.setSize([Math.max(380, Number(restored.nodeSize[0])), Math.max(460, Number(restored.nodeSize[1]))]);
                    }
                }
                if (typeof o?.properties?.[PROP_IO_KEY] === "boolean") {
                    state.io_collapsed = o.properties[PROP_IO_KEY];
                } else if (typeof node.properties?.[PROP_IO_KEY] === "boolean") {
                    state.io_collapsed = node.properties[PROP_IO_KEY];
                }
                state.io_collapsed = Boolean(state.io_collapsed);
                node.__h3rSlotsCollapsed = state.io_collapsed;
                node.properties = node.properties || {};
                node.properties[PROP_IO_KEY] = state.io_collapsed;

                updateModeUI();
                loadPreviewVideo(state.video_path, false);
                updateTrimVisuals();
                switchTab(state.active_tab || "refine");
                ioCtrl.applyCollapse(true);

                fFaceDet.el.value = wFaceDet?.value || fFaceDet.el.value;
                fHandDet.el.value = wHandDet?.value || fHandDet.el.value;
                fSamModel.el.value = wSamName?.value || "sam2.1_b.pt";
                fFaceCanvas.el.value = wFaceCanvas?.value || "512";
                fHandCanvas.el.value = wHandCanvas?.value || "768";
                fFaceDen.setDisplay(wFaceDen?.value ?? 0.20);
                fHandDen.setDisplay(wHandDen?.value ?? 0.22);
                fConf.setDisplay(state.confidence);
                fFeather.setDisplay(state.feather);
                fpTa.value = wFacePrompt?.value || "";
                hpTa.value = wHandPrompt?.value || "";
                fSteps.setDisplay(wSteps?.value ?? 4);
                fCompTile.el.value = String(state.compare_tile_size || 256);
                fSamp.el.value = wSamp?.value || fSamp.el.value;
                fSched.el.value = wSched?.value || fSched.el.value;
                seedInp.value = wSeed?.value ?? 0;
                updateSeedBtn();
                renderFaceStrip();
            };

            // Initial UI refresh
            node.__h3rSlotsCollapsed = Boolean(state.io_collapsed);
            updateModeUI();
            renderFaceStrip();
            updateTrimVisuals();
            switchTab(state.active_tab);
            ioCtrl.applyCollapse(true);
            if (wSeed && Number(wSeed.value) === 0 && state.seed_mode === "randomize") {
                const initSeed = randomSeedVal();
                wSeed.value = initSeed;
                seedInp.value = String(initSeed);
            }
            syncToWidgets();

            return r;
        };
    },
});
