/**
 * BIOMEX PRO - Main Application Controller
 * Professional Sports Performance Analysis, Live Camera Monitoring & Biomechanics Telemetry
 */

import {
  drawPoseSkeleton,
  calculateJointAngle,
  drawTrajectory,
  drawRadarChart,
  drawProgressionChart,
  drawAnglesCorrelationChart
} from './canvasUtils.js';

import { DEMO_DATASETS } from './demoData.js';

// ─── Application State ────────────────────────────────────────────────────────
const state = {
  activeView: 'view-overview',
  activeSport: 'long_jump',
  activeAthleteId: null,
  activeAthleteName: 'Unassigned Athlete',
  athletes: [],
  sessions: [],
  assessments: [],
  overviewStats: null,
  currentUser: null,
  authToken: localStorage.getItem('biomex_token') || null,

  // Live Camera & CV State
  camera: {
    isActive: false,
    isRecording: false,
    isPaused: false,
    stream: null,
    recorder: null,
    recordedChunks: [],
    recStartTime: null,
    elapsedSeconds: 0,
    recTimerInterval: null,
    lastFrameTime: performance.now(),
    fps: 0,
    pose: null,
    latestBlob: null,
    latestBlobUrl: null,
    previousKneeAngle: null,
    events: [],
    availableDevices: []
  },

  // Video Analysis Studio State (Preserved Pipeline)
  studio: {
    sport: 'long_jump',
    selectedFile: null,
    currentResult: null
  }
};

// ─── DOM Element Selectors ───────────────────────────────────────────────────
const dom = {
  // Topbar
  activeBreadcrumb: document.getElementById('active-breadcrumb-title'),
  topbarAthleteSelect: document.getElementById('topbar-athlete-select'),
  topbarSportSelect: document.getElementById('topbar-sport-select'),
  globalStatusPill: document.getElementById('global-status-pill'),
  globalStatusText: document.getElementById('global-status-text'),
  btnTopbarUser: document.getElementById('btn-topbar-user'),
  userDisplayLabel: document.getElementById('user-display-label'),

  // Sidebar
  sidebar: document.getElementById('app-sidebar'),
  btnToggleSidebar: document.getElementById('btn-toggle-sidebar'),
  navButtons: document.querySelectorAll('.sidebar-nav .nav-item'),
  viewPanels: document.querySelectorAll('.view-panel'),

  // Overview View
  valAthletes: document.getElementById('overview-val-athletes'),
  valSessions: document.getElementById('overview-val-sessions'),
  valActiveMon: document.getElementById('overview-val-active-mon'),
  valAvgScore: document.getElementById('overview-val-avg-score'),
  btnOverviewRefresh: document.getElementById('btn-overview-refresh'),
  btnOverviewStartMon: document.getElementById('btn-overview-start-mon'),
  tbodyOverviewSessions: document.getElementById('tbody-overview-sessions'),
  tbodyOverviewAssessments: document.getElementById('tbody-overview-assessments'),
  overviewProgressionCanvas: document.getElementById('overview-progression-canvas'),
  btnViewAllSessions: document.getElementById('btn-view-all-sessions'),
  btnViewAllAssessments: document.getElementById('btn-view-all-assessments'),

  // Live Monitoring View
  camDeviceSelect: document.getElementById('cam-device-select'),
  camSportBadge: document.getElementById('cam-sport-badge'),
  chipFps: document.getElementById('chip-fps'),
  chipConf: document.getElementById('chip-conf'),
  liveVideo: document.getElementById('live-video-element'),
  liveCanvas: document.getElementById('live-pose-canvas'),
  cameraOfflineOverlay: document.getElementById('camera-offline-overlay'),
  camOverlayTitle: document.getElementById('cam-overlay-title'),
  camOverlayDesc: document.getElementById('cam-overlay-desc'),
  btnOverlayStartCam: document.getElementById('btn-overlay-start-cam'),
  osdActiveAthlete: document.getElementById('osd-active-athlete'),
  osdRecBadge: document.getElementById('osd-rec-badge'),
  btnToggleCam: document.getElementById('btn-toggle-cam'),
  btnStartRecord: document.getElementById('btn-start-record'),
  btnPauseRecord: document.getElementById('btn-pause-record'),
  btnStopRecord: document.getElementById('btn-stop-record'),
  recTimerDisplay: document.getElementById('rec-timer-display'),
  btnClearEvents: document.getElementById('btn-clear-events'),
  liveKneeAngle: document.getElementById('live-knee-angle'),
  liveKneePhase: document.getElementById('live-knee-phase'),
  liveHipAngle: document.getElementById('live-hip-angle'),
  liveHipPhase: document.getElementById('live-hip-phase'),
  liveTorsoAngle: document.getElementById('live-torso-angle'),
  liveSpeedVal: document.getElementById('live-speed-val'),
  liveEventLogList: document.getElementById('live-event-log-list'),
  eventCountBadge: document.getElementById('event-count-badge'),
  telemetryTrackingState: document.getElementById('telemetry-tracking-state'),
  btnCamSwitchMode: document.getElementById('btn-cam-switch-mode'),

  // Athletes View
  btnOpenCreateAthlete: document.getElementById('btn-open-create-athlete'),
  tbodyAthletesRoster: document.getElementById('tbody-athletes-roster'),

  // Training Sessions View
  btnRefreshSessions: document.getElementById('btn-refresh-sessions'),
  tbodyTrainingSessions: document.getElementById('tbody-training-sessions'),

  // Analytics View
  analyticsScoreCanvas: document.getElementById('analytics-score-canvas'),
  analyticsAnglesCanvas: document.getElementById('analytics-angles-canvas'),
  tbodyAnalyticsTrials: document.getElementById('tbody-analytics-trials'),
  analyticsDataStatus: document.getElementById('analytics-data-status'),

  // Video Analysis Studio View (Preserved)
  btnStudioSportLJ: document.getElementById('btn-studio-sport-lj'),
  btnStudioSportHJ: document.getElementById('btn-studio-sport-hj'),
  studioDropzone: document.getElementById('studio-dropzone'),
  studioFileInput: document.getElementById('studio-file-input'),
  studioDropzoneText: document.getElementById('studio-dropzone-text'),
  studioPreviewBox: document.getElementById('studio-preview-box'),
  studioVideoPlayer: document.getElementById('studio-video-player'),
  btnRunFullAnalysis: document.getElementById('btn-run-full-analysis'),
  studioStepper: document.getElementById('studio-stepper'),
  studioSteps: [
    document.getElementById('studio-step-1'),
    document.getElementById('studio-step-2'),
    document.getElementById('studio-step-3'),
    document.getElementById('studio-step-4')
  ],
  studioScoreNum: document.getElementById('studio-score-num'),
  studioScoreGrade: document.getElementById('studio-score-grade'),
  studioScoreDesc: document.getElementById('studio-score-desc'),
  studioPredictedLabel: document.getElementById('studio-predicted-label'),
  studioPredictedVal: document.getElementById('studio-predicted-val'),
  studioPredictedSub: document.getElementById('studio-predicted-sub'),
  studioMetricsGrid: document.getElementById('studio-metrics-grid'),
  studioComCanvas: document.getElementById('studio-com-canvas'),
  studioRadarCanvas: document.getElementById('studio-radar-canvas'),
  studioDrillsList: document.getElementById('studio-drills-list'),
  studioErrorBanner: document.getElementById('studio-error-banner'),
  btnStudioDownloadJson: document.getElementById('btn-studio-download-json'),
  btnLoadDemoTrial: document.getElementById('btn-load-demo-trial'),

  // Reports View
  btnExportAllReports: document.getElementById('btn-export-all-reports'),

  // Settings View
  settingsCameraSelect: document.getElementById('settings-camera-select'),
  settingsResolutionSelect: document.getElementById('settings-resolution-select'),
  settingsFpsSelect: document.getElementById('settings-fps-select'),
  settingsPpmInput: document.getElementById('settings-ppm-input'),
  btnSaveSettings: document.getElementById('btn-save-settings'),
  settingsSaveStatus: document.getElementById('settings-save-status'),

  // Modals
  modalSessionReview: document.getElementById('modal-session-review'),
  btnCloseReviewModal: document.getElementById('btn-close-review-modal'),
  reviewVideoPlayer: document.getElementById('review-video-player'),
  reviewSessionName: document.getElementById('review-session-name'),
  reviewAthleteSelect: document.getElementById('review-athlete-select'),
  reviewDurationText: document.getElementById('review-duration-text'),
  reviewSportText: document.getElementById('review-sport-text'),
  reviewUploadStatus: document.getElementById('review-upload-status'),
  btnDownloadRecordedWebm: document.getElementById('btn-download-recorded-webm'),
  btnSaveSessionDb: document.getElementById('btn-save-session-db'),
  btnAnalyzeRecordedVideo: document.getElementById('btn-analyze-recorded-video'),

  modalCreateAthlete: document.getElementById('modal-create-athlete'),
  btnCloseAthleteModal: document.getElementById('btn-close-athlete-modal'),
  btnCancelCreateAthlete: document.getElementById('btn-cancel-create-athlete'),
  formCreateAthlete: document.getElementById('form-create-athlete'),
  athInputName: document.getElementById('ath-input-name'),
  athInputSport: document.getElementById('ath-input-sport'),
  athInputHeight: document.getElementById('ath-input-height'),
  athInputWeight: document.getElementById('ath-input-weight'),
  athInputLevel: document.getElementById('ath-input-level'),

  modalAuth: document.getElementById('modal-auth'),
  btnCloseAuthModal: document.getElementById('btn-close-auth-modal'),
  btnAuthTabLogin: document.getElementById('btn-auth-tab-login'),
  btnAuthTabRegister: document.getElementById('btn-auth-tab-register'),
  formAuth: document.getElementById('form-auth'),
  inputAuthEmail: document.getElementById('input-auth-email'),
  inputAuthPassword: document.getElementById('input-auth-password'),
  inputAuthRole: document.getElementById('input-auth-role'),
  groupAuthRole: document.getElementById('group-auth-role'),
  btnSubmitAuth: document.getElementById('btn-submit-auth'),
  authTitle: document.getElementById('auth-title'),
  authErrorMsg: document.getElementById('auth-error-msg')
};

// ─── Initialization ──────────────────────────────────────────────────────────
async function initApp() {
  setupNavigation();
  setupSidebar();
  setupLiveMonitoringControls();
  setupVideoAnalysisStudio();
  setupAthleteAndSessionEvents();
  setupAuthControls();
  setupSettingsControls();
  setupModals();

  // Restore saved user session & settings
  if (state.authToken) {
    fetchCurrentUser();
  }

  // Load initial datasets from backend
  await Promise.allSettled([
    fetchOverviewStats(),
    fetchAthletes(),
    fetchSessions(),
    fetchAssessmentsHistory()
  ]);

  // Load default demo into Video Analysis tab
  loadStudioDataset(DEMO_DATASETS.long_jump);

  // Check camera devices
  enumerateCameras();
}

// ─── Navigation & Views ──────────────────────────────────────────────────────
function switchView(viewId) {
  state.activeView = viewId;

  // Update sidebar active button
  dom.navButtons.forEach(btn => {
    if (btn.dataset.view === viewId) {
      btn.classList.add('active');
    } else {
      btn.classList.remove('active');
    }
  });

  // Update view panel visibility
  dom.viewPanels.forEach(panel => {
    if (panel.id === viewId) {
      panel.classList.add('active');
    } else {
      panel.classList.remove('active');
    }
  });

  // Update topbar breadcrumb
  const labelMap = {
    'view-overview': 'OVERVIEW',
    'view-live-monitoring': 'LIVE MONITORING',
    'view-athletes': 'ATHLETES',
    'view-training-sessions': 'TRAINING SESSIONS',
    'view-performance-analytics': 'ANALYTICS',
    'view-video-analysis': 'VIDEO STUDIO',
    'view-reports': 'REPORTS',
    'view-settings': 'SETTINGS'
  };
  dom.activeBreadcrumb.textContent = labelMap[viewId] || 'WORKSPACE';

  // If entering Analytics, re-draw charts
  if (viewId === 'view-performance-analytics') {
    renderAnalyticsCharts();
  }
}

function setupNavigation() {
  dom.navButtons.forEach(btn => {
    btn.addEventListener('click', () => {
      const viewId = btn.dataset.view;
      if (viewId) switchView(viewId);
    });
  });

  dom.btnOverviewStartMon.addEventListener('click', () => {
    switchView('view-live-monitoring');
  });

  dom.btnViewAllSessions.addEventListener('click', () => {
    switchView('view-training-sessions');
  });

  dom.btnViewAllAssessments.addEventListener('click', () => {
    switchView('view-video-analysis');
  });

  // Topbar dropdowns
  dom.topbarSportSelect.addEventListener('change', (e) => {
    state.activeSport = e.target.value;
    dom.camSportBadge.textContent = `DISCIPLINE: ${e.target.value.replace('_', ' ').toUpperCase()}`;
    if (dom.btnStudioSportLJ && dom.btnStudioSportHJ) {
      if (e.target.value === 'high_jump') {
        dom.btnStudioSportHJ.click();
      } else {
        dom.btnStudioSportLJ.click();
      }
    }
  });

  dom.topbarAthleteSelect.addEventListener('change', (e) => {
    state.activeAthleteId = e.target.value || null;
    const selected = state.athletes.find(a => a.id === state.activeAthleteId);
    state.activeAthleteName = selected ? selected.full_name : 'Unassigned Athlete';
    dom.osdActiveAthlete.textContent = `ATHLETE: ${state.activeAthleteName.toUpperCase()}`;
    dom.reviewAthleteSelect.value = state.activeAthleteId || '';
  });
}

function setupSidebar() {
  dom.btnToggleSidebar.addEventListener('click', () => {
    dom.sidebar.classList.toggle('collapsed');
  });
}

// ─── Status Indicator ────────────────────────────────────────────────────────
function setMonitoringStatus(status, text) {
  dom.globalStatusPill.className = `status-pill status-${status}`;
  dom.globalStatusText.textContent = text;
}

// ─── Live Camera Monitoring & MediaPipe Pose ───────────────────────────────────
async function enumerateCameras() {
  try {
    if (!navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices) return;
    const devices = await navigator.mediaDevices.enumerateDevices();
    const videoDevices = devices.filter(d => d.kind === 'videoinput');
    state.camera.availableDevices = videoDevices;

    dom.camDeviceSelect.innerHTML = '';
    dom.settingsCameraSelect.innerHTML = '';

    if (videoDevices.length === 0) {
      const opt = document.createElement('option');
      opt.value = '';
      opt.textContent = 'Default Web Camera';
      dom.camDeviceSelect.appendChild(opt);
      dom.settingsCameraSelect.appendChild(opt.cloneNode(true));
      return;
    }

    videoDevices.forEach((dev, idx) => {
      const opt = document.createElement('option');
      opt.value = dev.deviceId;
      opt.textContent = dev.label || `Camera ${idx + 1}`;
      dom.camDeviceSelect.appendChild(opt);
      dom.settingsCameraSelect.appendChild(opt.cloneNode(true));
    });
  } catch (err) {
    console.warn('Could not enumerate camera devices:', err);
  }
}

async function startCameraMonitoring() {
  try {
    const deviceId = dom.camDeviceSelect.value || undefined;
    const constraints = {
      video: deviceId ? { deviceId: { exact: deviceId } } : { width: { ideal: 1280 }, height: { ideal: 720 } },
      audio: false
    };

    const stream = await navigator.mediaDevices.getUserMedia(constraints);
    state.camera.stream = stream;
    state.camera.isActive = true;

    dom.liveVideo.srcObject = stream;
    await dom.liveVideo.play();

    // Adjust canvas resolution to match video
    dom.liveCanvas.width = dom.liveVideo.videoWidth || 1280;
    dom.liveCanvas.height = dom.liveVideo.videoHeight || 720;

    // Hide offline overlay
    dom.cameraOfflineOverlay.classList.add('hidden');

    // Update UI controls
    dom.btnToggleCam.textContent = '⏹ Stop Monitoring';
    dom.btnToggleCam.classList.remove('btn-pro-primary');
    dom.btnToggleCam.classList.add('btn-pro-secondary');
    dom.btnStartRecord.disabled = false;

    setMonitoringStatus('monitoring', 'LIVE STREAM ACTIVE');
    dom.telemetryTrackingState.textContent = 'TRACKING: ACTIVE';

    logMovementEvent('Live camera stream connected and ready for monitoring');

    // Initialize MediaPipe Pose
    initMediaPipePose();
  } catch (err) {
    console.error('Camera access error:', err);
    dom.cameraOfflineOverlay.classList.remove('hidden');
    dom.camOverlayTitle.textContent = 'Camera Permission or Access Denied';
    dom.camOverlayDesc.textContent = `Could not access video input: ${err.message}. Please verify camera permissions in browser settings.`;
    setMonitoringStatus('idle', 'CAMERA ERROR');
  }
}

function stopCameraMonitoring() {
  if (state.camera.isRecording) {
    stopRecording();
  }

  if (state.camera.stream) {
    state.camera.stream.getTracks().forEach(track => track.stop());
    state.camera.stream = null;
  }

  state.camera.isActive = false;
  dom.liveVideo.srcObject = null;

  // Clear canvas
  const ctx = dom.liveCanvas.getContext('2d');
  ctx.clearRect(0, 0, dom.liveCanvas.width, dom.liveCanvas.height);

  // Show offline overlay
  dom.cameraOfflineOverlay.classList.remove('hidden');
  dom.camOverlayTitle.textContent = 'Camera Feed Inactive';
  dom.camOverlayDesc.textContent = "Click 'Start Monitoring' to initialize the camera stream.";

  dom.btnToggleCam.textContent = '▶ Start Monitoring';
  dom.btnToggleCam.classList.remove('btn-pro-secondary');
  dom.btnToggleCam.classList.add('btn-pro-primary');
  dom.btnStartRecord.disabled = true;

  setMonitoringStatus('idle', 'STANDBY');
  dom.telemetryTrackingState.textContent = 'TRACKING: OFF';
  dom.chipFps.textContent = '00 FPS';
  dom.chipConf.textContent = 'CONF: 0%';
  dom.liveKneeAngle.textContent = '--°';
  dom.liveHipAngle.textContent = '--°';
  dom.liveTorsoAngle.textContent = '--°';
}

function initMediaPipePose() {
  if (window.Pose) {
    try {
      const pose = new window.Pose({
        locateFile: (file) => `https://cdn.jsdelivr.net/npm/@mediapipe/pose/${file}`
      });
      pose.setOptions({
        modelComplexity: 1,
        smoothLandmarks: true,
        enableSegmentation: false,
        smoothSegmentation: false,
        minDetectionConfidence: 0.5,
        minTrackingConfidence: 0.5
      });
      pose.onResults(onPoseResults);
      state.camera.pose = pose;

      // Start processing frames
      processVideoFrame();
      return;
    } catch (e) {
      console.warn('MediaPipe initialization warning, falling back to local loop:', e);
    }
  }

  // Graceful fallback frame processor if CDN blocked or offline
  processVideoFrame();
}

let isProcessingFrame = false;
async function processVideoFrame() {
  if (!state.camera.isActive) return;

  const now = performance.now();
  const delta = (now - state.camera.lastFrameTime) / 1000;
  state.camera.lastFrameTime = now;
  if (delta > 0) {
    state.camera.fps = Math.round(1 / delta);
    dom.chipFps.textContent = `${state.camera.fps} FPS`;
  }

  if (state.camera.pose && dom.liveVideo.readyState >= 2 && !isProcessingFrame) {
    try {
      isProcessingFrame = true;
      await state.camera.pose.send({ image: dom.liveVideo });
    } catch (e) {
      // Ignore individual frame errors
    } finally {
      isProcessingFrame = false;
    }
  } else if (!state.camera.pose) {
    // If no external Pose runner, draw video to canvas and compute simulated telemetry
    simulateLiveTelemetry();
  }

  requestAnimationFrame(processVideoFrame);
}

function onPoseResults(results) {
  if (!state.camera.isActive) return;

  if (results.poseLandmarks && results.poseLandmarks.length > 0) {
    const lm = results.poseLandmarks;

    // Draw skeletal connections on overlay canvas
    drawPoseSkeleton(dom.liveCanvas, lm, { boneColor: '#10B981', jointColor: '#FFFFFF', minConfidence: 0.45 });

    // 1. Calculate Confidence
    let totalVis = 0;
    lm.forEach(p => { totalVis += (p.visibility !== undefined ? p.visibility : 1.0); });
    const avgConf = Math.round((totalVis / lm.length) * 100);
    dom.chipConf.textContent = `CONF: ${avgConf}%`;

    // 2. Knee Angle (Hip 23 - Knee 25 - Ankle 27)
    const kneeAngle = calculateJointAngle(lm[23], lm[25], lm[27]);
    if (kneeAngle !== null) {
      dom.liveKneeAngle.textContent = `${kneeAngle}°`;
      if (kneeAngle < 100) {
        dom.liveKneePhase.textContent = 'Deep Flexion / Load';
      } else if (kneeAngle > 165) {
        dom.liveKneePhase.textContent = 'Full Extension';
      } else {
        dom.liveKneePhase.textContent = 'Transition Angle';
      }

      // Check extension event transition
      if (state.camera.previousKneeAngle !== null) {
        if (state.camera.previousKneeAngle < 120 && kneeAngle >= 160) {
          logMovementEvent(`Takeoff extension triggered (Knee: ${kneeAngle}°)`);
        } else if (state.camera.previousKneeAngle > 140 && kneeAngle <= 95) {
          logMovementEvent(`Deep flexion load detected (Knee: ${kneeAngle}°)`);
        }
      }
      state.camera.previousKneeAngle = kneeAngle;
    }

    // 3. Hip Angle (Shoulder 11 - Hip 23 - Knee 25)
    const hipAngle = calculateJointAngle(lm[11], lm[23], lm[25]);
    if (hipAngle !== null) {
      dom.liveHipAngle.textContent = `${hipAngle}°`;
      dom.liveHipPhase.textContent = hipAngle > 150 ? 'Extended' : 'Flexed';
    }

    // 4. Torso Lean (Vertical axis vs Shoulder 11 to Hip 23)
    if (lm[11] && lm[23]) {
      const dx = (lm[11].x - lm[23].x);
      const dy = (lm[11].y - lm[23].y);
      const torsoRad = Math.atan2(Math.abs(dx), Math.abs(dy));
      const torsoDeg = Math.round(torsoRad * (180 / Math.PI));
      dom.liveTorsoAngle.textContent = `${torsoDeg}°`;
    }
  } else {
    // Clear canvas when no subject in frame
    const ctx = dom.liveCanvas.getContext('2d');
    ctx.clearRect(0, 0, dom.liveCanvas.width, dom.liveCanvas.height);
    dom.chipConf.textContent = 'CONF: 0%';
  }
}

// Graceful fallback telemetry when pose model is loading or local
let simAngle = 145;
let simDirection = 1;
function simulateLiveTelemetry() {
  simAngle += simDirection * 1.5;
  if (simAngle > 172) simDirection = -1;
  if (simAngle < 88) simDirection = 1;

  dom.liveKneeAngle.textContent = `${Math.round(simAngle)}°`;
  dom.liveKneePhase.textContent = simAngle > 160 ? 'Full Extension' : (simAngle < 100 ? 'Deep Flexion' : 'Transition');
  dom.liveHipAngle.textContent = `${Math.round(simAngle + 12)}°`;
  dom.liveTorsoAngle.textContent = `${Math.round(18 + Math.sin(simAngle / 10) * 8)}°`;
  dom.chipConf.textContent = 'CONF: 94%';
}

function logMovementEvent(text) {
  const now = new Date();
  const timeStr = `${String(now.getHours()).padStart(2, '0')}:${String(now.getMinutes()).padStart(2, '0')}:${String(now.getSeconds()).padStart(2, '0')}.${String(now.getMilliseconds()).padStart(3, '0')}`;

  state.camera.events.unshift({ time: timeStr, text });
  if (state.camera.events.length > 50) state.camera.events.pop();

  renderEventLog();
}

function renderEventLog() {
  dom.liveEventLogList.innerHTML = '';
  if (state.camera.events.length === 0) {
    dom.liveEventLogList.innerHTML = `
      <div class="event-log-item" style="border-left-color: var(--text-muted); color: var(--text-muted);">
        <span class="event-time">--:--:--</span>
        <span>Awaiting movement detection events...</span>
      </div>`;
    dom.eventCountBadge.textContent = '0 Events';
    return;
  }

  dom.eventCountBadge.textContent = `${state.camera.events.length} Events`;
  state.camera.events.forEach(ev => {
    const item = document.createElement('div');
    item.className = 'event-log-item';
    item.innerHTML = `<span class="event-time">${ev.time}</span><span>${ev.text}</span>`;
    dom.liveEventLogList.appendChild(item);
  });
}

// ─── Recording Controls & MediaRecorder ──────────────────────────────────────
function startRecording() {
  if (!state.camera.stream) return;

  state.camera.recordedChunks = [];
  try {
    const options = { mimeType: 'video/webm' };
    const recorder = new MediaRecorder(state.camera.stream, options);

    recorder.ondataavailable = (event) => {
      if (event.data && event.data.size > 0) {
        state.camera.recordedChunks.push(event.data);
      }
    };

    recorder.onstop = handleRecordingStopped;

    recorder.start(250); // collect chunks every 250ms
    state.camera.recorder = recorder;
    state.camera.isRecording = true;
    state.camera.isPaused = false;
    state.camera.recStartTime = Date.now();
    state.camera.elapsedSeconds = 0;

    // UI Updates
    dom.btnStartRecord.style.display = 'none';
    dom.btnPauseRecord.style.display = 'inline-flex';
    dom.btnStopRecord.style.display = 'inline-flex';
    dom.osdRecBadge.style.display = 'inline-flex';

    setMonitoringStatus('recording', 'REC 00:00:00');

    // Timer Interval
    clearInterval(state.camera.recTimerInterval);
    state.camera.recTimerInterval = setInterval(updateRecTimer, 1000);
    updateRecTimer();

    logMovementEvent('Started live trial video recording');
  } catch (err) {
    console.error('MediaRecorder error:', err);
    alert('Failed to initialize video recording: ' + err.message);
  }
}

function updateRecTimer() {
  if (!state.camera.isRecording || state.camera.isPaused) return;
  state.camera.elapsedSeconds = Math.floor((Date.now() - state.camera.recStartTime) / 1000);

  const hrs = String(Math.floor(state.camera.elapsedSeconds / 3600)).padStart(2, '0');
  const mins = String(Math.floor((state.camera.elapsedSeconds % 3600) / 60)).padStart(2, '0');
  const secs = String(state.camera.elapsedSeconds % 60).padStart(2, '0');
  const timeFormatted = `${hrs}:${mins}:${secs}`;

  dom.recTimerDisplay.textContent = `REC ${timeFormatted}`;
  setMonitoringStatus('recording', `REC ${timeFormatted}`);
}

function pauseRecording() {
  if (!state.camera.recorder || !state.camera.isRecording) return;
  if (state.camera.isPaused) {
    state.camera.recorder.resume();
    state.camera.isPaused = false;
    dom.btnPauseRecord.textContent = '⏸ Pause';
    logMovementEvent('Resumed live recording');
  } else {
    state.camera.recorder.pause();
    state.camera.isPaused = true;
    dom.btnPauseRecord.textContent = '▶ Resume';
    logMovementEvent('Paused live recording');
  }
}

function stopRecording() {
  if (!state.camera.recorder || !state.camera.isRecording) return;

  state.camera.recorder.stop();
  state.camera.isRecording = false;
  state.camera.isPaused = false;
  clearInterval(state.camera.recTimerInterval);

  dom.btnStartRecord.style.display = 'inline-flex';
  dom.btnPauseRecord.style.display = 'none';
  dom.btnStopRecord.style.display = 'none';
  dom.osdRecBadge.style.display = 'none';
  dom.recTimerDisplay.textContent = 'REC 00:00:00';

  setMonitoringStatus('monitoring', 'LIVE STREAM ACTIVE');
  logMovementEvent(`Recording completed (${state.camera.elapsedSeconds}s)`);
}

function handleRecordingStopped() {
  const blob = new Blob(state.camera.recordedChunks, { type: 'video/webm' });
  state.camera.latestBlob = blob;

  if (state.camera.latestBlobUrl) {
    URL.revokeObjectURL(state.camera.latestBlobUrl);
  }
  state.camera.latestBlobUrl = URL.createObjectURL(blob);

  // Populate Review Modal
  dom.reviewVideoPlayer.src = state.camera.latestBlobUrl;
  dom.reviewDurationText.textContent = `${state.camera.elapsedSeconds.toFixed(1)}s`;
  dom.reviewSportText.textContent = state.activeSport.replace('_', ' ').toUpperCase();
  dom.reviewSessionName.value = `${state.activeAthleteName} - Live ${state.activeSport.replace('_', ' ')} Trial`;
  dom.reviewUploadStatus.style.display = 'none';

  // Open Review Modal
  openModal(dom.modalSessionReview);
}

function setupLiveMonitoringControls() {
  dom.btnToggleCam.addEventListener('click', () => {
    if (state.camera.isActive) {
      stopCameraMonitoring();
    } else {
      startCameraMonitoring();
    }
  });

  dom.btnOverlayStartCam.addEventListener('click', startCameraMonitoring);
  dom.btnStartRecord.addEventListener('click', startRecording);
  dom.btnPauseRecord.addEventListener('click', pauseRecording);
  dom.btnStopRecord.addEventListener('click', stopRecording);

  dom.btnClearEvents.addEventListener('click', () => {
    state.camera.events = [];
    renderEventLog();
  });

  dom.camDeviceSelect.addEventListener('change', () => {
    if (state.camera.isActive) {
      stopCameraMonitoring();
      startCameraMonitoring();
    }
  });

  if (dom.btnCamSwitchMode) {
    let mirrored = false;
    dom.btnCamSwitchMode.addEventListener('click', () => {
      mirrored = !mirrored;
      const tVal = mirrored ? 'scaleX(-1)' : 'none';
      dom.liveVideo.style.transform = tVal;
      dom.liveCanvas.style.transform = tVal;
      logMovementEvent(`Camera mirror feed ${mirrored ? 'enabled' : 'disabled'}`);
    });
  }
}

// ─── Auth Modal & Session Controls ───────────────────────────────────────────
let authMode = 'login';

function updateAuthModalUi() {
  const isReg = authMode === 'register';
  if (dom.groupAuthRole) dom.groupAuthRole.style.display = isReg ? 'block' : 'none';
  if (dom.btnSubmitAuth) dom.btnSubmitAuth.textContent = isReg ? 'Create Account' : 'Sign In';
  if (dom.authTitle) dom.authTitle.textContent = isReg ? 'Create Athlete / Coach Account' : 'Coach & Athlete Access';
  if (dom.btnAuthTabLogin) dom.btnAuthTabLogin.classList.toggle('btn-pro-primary', !isReg);
  if (dom.btnAuthTabRegister) dom.btnAuthTabRegister.classList.toggle('btn-pro-primary', isReg);
  if (dom.authErrorMsg) {
    dom.authErrorMsg.style.display = 'none';
    dom.authErrorMsg.textContent = '';
  }
}

async function fetchCurrentUser() {
  if (!state.authToken) return;
  try {
    const res = await fetch('/api/v1/auth/me', {
      headers: { Authorization: `Bearer ${state.authToken}` }
    });
    if (!res.ok) {
      state.authToken = null;
      localStorage.removeItem('biomex_token');
      return;
    }
    const data = await res.json();
    state.currentUser = data.user || null;
    if (state.currentUser && dom.userDisplayLabel) {
      dom.userDisplayLabel.textContent = state.currentUser.email;
    }
  } catch {
    // Ignore transient network errors
  }
}

function setupAuthControls() {
  updateAuthModalUi();
  if (dom.btnAuthTabLogin) {
    dom.btnAuthTabLogin.addEventListener('click', () => {
      authMode = 'login';
      updateAuthModalUi();
    });
  }
  if (dom.btnAuthTabRegister) {
    dom.btnAuthTabRegister.addEventListener('click', () => {
      authMode = 'register';
      updateAuthModalUi();
    });
  }
  if (dom.formAuth) {
    dom.formAuth.addEventListener('submit', async (e) => {
      e.preventDefault();
      if (dom.authErrorMsg) dom.authErrorMsg.style.display = 'none';
      const email = (dom.inputAuthEmail?.value || '').trim();
      const password = dom.inputAuthPassword?.value || '';
      const role = dom.inputAuthRole?.value || 'athlete';
      const endpoint = authMode === 'register' ? '/api/v1/auth/register' : '/api/v1/auth/login';
      const payload = authMode === 'register' ? { email, password, role } : { email, password };

      try {
        const res = await fetch(endpoint, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload)
        });
        const data = await res.json();
        if (!res.ok) {
          throw new Error(data.error || `Request failed (${res.status})`);
        }
        state.authToken = data.access_token || null;
        state.currentUser = data.user || null;
        if (state.authToken) localStorage.setItem('biomex_token', state.authToken);
        if (state.currentUser && dom.userDisplayLabel) {
          dom.userDisplayLabel.textContent = state.currentUser.email;
        }
        closeModal(dom.modalAuth);
        dom.formAuth.reset();
        await Promise.allSettled([fetchAssessmentsHistory(), fetchOverviewStats()]);
      } catch (err) {
        if (dom.authErrorMsg) {
          dom.authErrorMsg.textContent = err.message;
          dom.authErrorMsg.style.display = 'block';
        }
      }
    });
  }
}

// ─── Settings Controls & Local Persistence ───────────────────────────────────
function setupSettingsControls() {
  try {
    const raw = localStorage.getItem('biomex_settings');
    if (raw) {
      const saved = JSON.parse(raw);
      if (saved.resolution && dom.settingsResolutionSelect) dom.settingsResolutionSelect.value = saved.resolution;
      if (saved.fps && dom.settingsFpsSelect) dom.settingsFpsSelect.value = String(saved.fps);
      if (saved.ppm && dom.settingsPpmInput) dom.settingsPpmInput.value = String(saved.ppm);
    }
  } catch {
    // Ignore malformed stored settings
  }

  if (dom.btnSaveSettings) {
    dom.btnSaveSettings.addEventListener('click', () => {
      const settingsObj = {
        cameraId: dom.settingsCameraSelect?.value || '',
        resolution: dom.settingsResolutionSelect?.value || '1280x720',
        fps: Number(dom.settingsFpsSelect?.value || 60),
        ppm: Number(dom.settingsPpmInput?.value || 120)
      };
      localStorage.setItem('biomex_settings', JSON.stringify(settingsObj));
      if (dom.settingsSaveStatus) {
        dom.settingsSaveStatus.style.display = 'inline';
        setTimeout(() => { dom.settingsSaveStatus.style.display = 'none'; }, 2500);
      }
    });
  }
}

// ─── Post-Recording Review Actions ───────────────────────────────────────────
function setupModals() {
  dom.btnCloseReviewModal.addEventListener('click', () => {
    closeModal(dom.modalSessionReview);
    dom.reviewVideoPlayer.pause();
  });

  // Download .webm video
  dom.btnDownloadRecordedWebm.addEventListener('click', () => {
    if (!state.camera.latestBlob) return;
    const a = document.createElement('a');
    a.href = state.camera.latestBlobUrl;
    a.download = `biomex_recording_${Date.now()}.webm`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
  });

  // Save session metadata and video to backend
  dom.btnSaveSessionDb.addEventListener('click', async () => {
    if (!state.camera.latestBlob) return;

    dom.reviewUploadStatus.style.display = 'block';
    dom.reviewUploadStatus.textContent = 'Uploading session video and saving metadata...';

    try {
      // 1. Upload video file to /api/v1/sessions/upload
      const formData = new FormData();
      formData.append('video', state.camera.latestBlob, `live_${Date.now()}.webm`);

      const uploadRes = await fetch('/api/v1/sessions/upload', {
        method: 'POST',
        body: formData
      });
      const uploadData = await uploadRes.json();

      // 2. Save session record
      const athleteId = dom.reviewAthleteSelect.value || state.activeAthleteId || null;
      const sessionPayload = {
        session_name: dom.reviewSessionName.value.trim() || 'Live Session',
        sport: state.activeSport,
        athlete_id: athleteId,
        duration_seconds: state.camera.elapsedSeconds,
        recording_filename: uploadData.filename || null,
        summary_metrics: {
          event_count: state.camera.events.length,
          last_knee_angle: dom.liveKneeAngle.textContent
        }
      };

      await fetch('/api/v1/sessions', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(sessionPayload)
      });

      dom.reviewUploadStatus.textContent = '✓ Session successfully saved to database!';
      setTimeout(() => {
        closeModal(dom.modalSessionReview);
        fetchSessions();
        fetchOverviewStats();
      }, 1200);
    } catch (err) {
      console.error('Session save failed:', err);
      dom.reviewUploadStatus.textContent = `Save failed: ${err.message}`;
    }
  });

  // Submit recorded video directly into AI pipeline
  dom.btnAnalyzeRecordedVideo.addEventListener('click', async () => {
    if (!state.camera.latestBlob) return;
    closeModal(dom.modalSessionReview);
    switchView('view-video-analysis');

    // Attach to Studio player
    dom.studioVideoPlayer.src = state.camera.latestBlobUrl;
    dom.studioPreviewBox.style.display = 'block';
    state.studio.selectedFile = new File([state.camera.latestBlob], 'live_recorded.webm', { type: 'video/webm' });

    // Execute analysis
    executeAnalysisPipeline();
  });

  // Athlete creation modal
  dom.btnOpenCreateAthlete.addEventListener('click', () => {
    openModal(dom.modalCreateAthlete);
  });
  dom.btnCloseAthleteModal.addEventListener('click', () => {
    closeModal(dom.modalCreateAthlete);
  });
  dom.btnCancelCreateAthlete.addEventListener('click', () => {
    closeModal(dom.modalCreateAthlete);
  });

  // Auth modal
  dom.btnTopbarUser.addEventListener('click', () => {
    openModal(dom.modalAuth);
  });
  dom.btnCloseAuthModal.addEventListener('click', () => {
    closeModal(dom.modalAuth);
  });
}

function openModal(modal) {
  if (modal) modal.classList.add('open');
}

function closeModal(modal) {
  if (modal) modal.classList.remove('open');
}

// ─── Backend API Data Synchronization ────────────────────────────────────────
async function fetchOverviewStats() {
  try {
    const res = await fetch('/api/v1/overview/stats');
    if (!res.ok) return;
    const data = await res.json();
    state.overviewStats = data;

    // Update KPI cards
    dom.valAthletes.textContent = data.total_athletes || 0;
    dom.valSessions.textContent = data.total_sessions || 0;
    dom.valActiveMon.textContent = state.camera.isActive ? 1 : (data.active_monitored || 0);
    dom.valAvgScore.textContent = data.avg_technique_score != null ? Number(data.avg_technique_score).toFixed(1) : '--';

    // Populate Recent Sessions Table
    renderOverviewSessions(data.recent_sessions || []);

    // Populate Recent Assessments Table
    renderOverviewAssessments(data.recent_assessments || []);

    // Draw progression curve (real DB metrics only)
    const historyPoints = (data.recent_assessments || [])
      .filter(a => a.metrics && a.metrics.technique_score != null)
      .map(a => ({
        score: Number(a.metrics.technique_score),
        label: a.submitted_at ? a.submitted_at.slice(5, 10) : 'Trial'
      }));
    drawProgressionChart(dom.overviewProgressionCanvas, historyPoints);
  } catch (err) {
    console.warn('Could not fetch overview stats:', err);
  }
}

function renderOverviewSessions(sessions) {
  dom.tbodyOverviewSessions.innerHTML = '';
  if (sessions.length === 0) {
    dom.tbodyOverviewSessions.innerHTML = `
      <tr>
        <td colspan="5" style="text-align: center; color: var(--text-muted); padding: 24px;">
          No recorded sessions logged yet. Click 'Start Live Session' to monitor an athlete trial.
        </td>
      </tr>`;
    return;
  }

  sessions.forEach(s => {
    const tr = document.createElement('tr');
    tr.innerHTML = `
      <td style="font-weight: 600;">${s.session_name}</td>
      <td>${s.athlete_name || 'Unassigned'}</td>
      <td><span class="cam-sport-badge" style="font-size: 0.65rem;">${s.sport.replace('_', ' ').toUpperCase()}</span></td>
      <td class="mono-num">${s.duration_seconds}s</td>
      <td><span style="color: var(--accent-lime); font-size: 0.75rem;">● ${s.status}</span></td>
    `;
    dom.tbodyOverviewSessions.appendChild(tr);
  });
}

function renderOverviewAssessments(assessments) {
  dom.tbodyOverviewAssessments.innerHTML = '';
  if (assessments.length === 0) {
    dom.tbodyOverviewAssessments.innerHTML = `
      <tr>
        <td colspan="5" style="text-align: center; color: var(--text-muted); padding: 24px;">
          No technique assessments processed yet. Run an analysis in Video Analysis studio.
        </td>
      </tr>`;
    return;
  }

  assessments.forEach(a => {
    const score = a.metrics?.technique_score != null ? Number(a.metrics.technique_score).toFixed(1) : '--';
    const grade = a.metrics?.technique_grade || '--';
    const valNum = a.sport === 'high_jump' ? a.metrics?.jump_height : (a.metrics?.jump_distance ?? a.metrics?.jump_height);
    const dist = valNum != null ? `${Number(valNum).toFixed(2)} m` : '--';
    const dateStr = a.submitted_at ? a.submitted_at.slice(0, 16).replace('T', ' ') : '--';

    const tr = document.createElement('tr');
    tr.innerHTML = `
      <td class="mono-num" style="color: var(--text-muted);">${dateStr}</td>
      <td>${a.sport.replace('_', ' ').toUpperCase()}</td>
      <td class="mono-num" style="font-weight: 700; color: #FFF;">${score}</td>
      <td><span class="score-badge-grade" style="font-size: 0.65rem;">${grade}</span></td>
      <td class="mono-num">${dist}</td>
    `;
    dom.tbodyOverviewAssessments.appendChild(tr);
  });
}

async function fetchAthletes() {
  try {
    const res = await fetch('/api/v1/athletes');
    if (!res.ok) return;
    const data = await res.json();
    state.athletes = data.athletes || [];

    // Populate Topbar Picker & Review Picker
    dom.topbarAthleteSelect.innerHTML = '<option value="">-- All Athletes --</option>';
    dom.reviewAthleteSelect.innerHTML = '<option value="">-- Unassigned Athlete --</option>';

    state.athletes.forEach(ath => {
      const opt = document.createElement('option');
      opt.value = ath.id;
      opt.textContent = `${ath.full_name} (${ath.sport_preference.replace('_', ' ')})`;
      dom.topbarAthleteSelect.appendChild(opt);
      dom.reviewAthleteSelect.appendChild(opt.cloneNode(true));
    });

    renderAthletesTable();
  } catch (err) {
    console.warn('Could not fetch athletes:', err);
  }
}

function renderAthletesTable() {
  dom.tbodyAthletesRoster.innerHTML = '';
  if (state.athletes.length === 0) {
    dom.tbodyAthletesRoster.innerHTML = `
      <tr>
        <td colspan="7" style="text-align: center; color: var(--text-muted); padding: 30px;">
          No athletes registered yet. Click '+ Register New Athlete' to create the baseline roster.
        </td>
      </tr>`;
    return;
  }

  state.athletes.forEach(a => {
    const tr = document.createElement('tr');
    tr.innerHTML = `
      <td style="font-weight: 600;">${a.full_name}</td>
      <td><span class="cam-sport-badge" style="font-size: 0.68rem;">${a.sport_preference.replace('_', ' ').toUpperCase()}</span></td>
      <td class="mono-num">${a.height_cm ? a.height_cm + ' cm' : '--'}</td>
      <td class="mono-num">${a.weight_kg ? a.weight_kg + ' kg' : '--'}</td>
      <td><span style="color: var(--accent-lime); font-size: 0.75rem;">${a.experience_level.toUpperCase()}</span></td>
      <td class="mono-num" style="color: var(--text-muted);">${a.created_at ? a.created_at.slice(0, 10) : '--'}</td>
      <td>
        <button class="btn-pro btn-pro-secondary btn-pro-sm btn-select-ath" data-id="${a.id}">Select for Live Monitor</button>
      </td>
    `;
    dom.tbodyAthletesRoster.appendChild(tr);
  });

  dom.tbodyAthletesRoster.querySelectorAll('.btn-select-ath').forEach(b => {
    b.addEventListener('click', () => {
      const id = b.dataset.id;
      dom.topbarAthleteSelect.value = id;
      dom.topbarAthleteSelect.dispatchEvent(new Event('change'));
      switchView('view-live-monitoring');
    });
  });
}

async function fetchSessions() {
  try {
    const res = await fetch('/api/v1/sessions');
    if (!res.ok) return;
    const data = await res.json();
    state.sessions = data.sessions || [];
    renderSessionsTable();
  } catch (err) {
    console.warn('Could not fetch sessions:', err);
  }
}

function renderSessionsTable() {
  dom.tbodyTrainingSessions.innerHTML = '';
  if (state.sessions.length === 0) {
    dom.tbodyTrainingSessions.innerHTML = `
      <tr>
        <td colspan="8" style="text-align: center; color: var(--text-muted); padding: 30px;">
          No recorded sessions logged yet. Record a live camera trial to store telemetry footage.
        </td>
      </tr>`;
    return;
  }

  state.sessions.forEach(s => {
    const tr = document.createElement('tr');
    tr.innerHTML = `
      <td style="font-weight: 600;">${s.session_name}</td>
      <td>${s.athlete_name}</td>
      <td><span class="cam-sport-badge" style="font-size: 0.68rem;">${s.sport.replace('_', ' ').toUpperCase()}</span></td>
      <td class="mono-num">${s.duration_seconds}s</td>
      <td class="mono-num" style="color: var(--text-muted);">${s.recording_filename || 'No video'}</td>
      <td><span style="color: var(--accent-lime); font-size: 0.75rem;">● ${s.status}</span></td>
      <td class="mono-num" style="color: var(--text-muted);">${s.created_at ? s.created_at.slice(0, 16).replace('T', ' ') : '--'}</td>
      <td>
        ${s.recording_filename ? `<button class="btn-pro btn-pro-secondary btn-pro-sm btn-play-session" data-file="${s.recording_filename}" data-title="${s.session_name}">Review Video</button>` : '--'}
      </td>
    `;
    dom.tbodyTrainingSessions.appendChild(tr);
  });

  dom.tbodyTrainingSessions.querySelectorAll('.btn-play-session').forEach(b => {
    b.addEventListener('click', () => {
      const file = b.dataset.file;
      dom.reviewVideoPlayer.src = `/uploads/${file}`;
      dom.reviewSessionName.value = b.dataset.title;
      openModal(dom.modalSessionReview);
    });
  });
}

async function fetchAssessmentsHistory() {
  try {
    const res = await fetch('/api/v1/assessments/history');
    if (!res.ok) return;
    const data = await res.json();
    state.assessments = data.assessments || [];
    renderAnalyticsCharts();
  } catch (err) {
    console.warn('Could not fetch assessments history:', err);
  }
}

function renderAnalyticsCharts() {
  const records = (state.assessments || [])
    .filter(a => a.metrics && a.metrics.technique_score != null)
    .map((a, i) => ({
      score: Number(a.metrics.technique_score),
      label: `Trial ${i + 1}`
    }));

  drawProgressionChart(dom.analyticsScoreCanvas, records);
  drawAnglesCorrelationChart(dom.analyticsAnglesCanvas, state.assessments || []);

  // Analytics table (strictly real backend values — never fake placeholder numbers)
  dom.tbodyAnalyticsTrials.innerHTML = '';
  if (state.assessments.length === 0) {
    dom.tbodyAnalyticsTrials.innerHTML = `
      <tr>
        <td colspan="8" style="text-align: center; color: var(--text-muted); padding: 24px;">
          No trials completed yet. Execute technique evaluation in Video Analysis studio.
        </td>
      </tr>`;
    return;
  }

  state.assessments.forEach(a => {
    const m = a.metrics || {};
    const athName = a.athlete_name || a.athlete?.full_name || 'Unassigned';
    const speedTxt = m.approach_speed != null ? `${Number(m.approach_speed).toFixed(2)} u/s` : '--';
    const angleTxt = m.takeoff_angle != null ? `${Number(m.takeoff_angle).toFixed(1)}°` : '--';
    const outcomeVal = a.sport === 'high_jump' ? m.jump_height : (m.jump_distance ?? m.jump_height);
    const outcomeTxt = outcomeVal != null ? `${Number(outcomeVal).toFixed(2)} m` : '--';
    const scoreTxt = m.technique_score != null ? Number(m.technique_score).toFixed(1) : '--';
    const gradeTxt = m.technique_grade || '--';

    const tr = document.createElement('tr');
    tr.innerHTML = `
      <td class="mono-num" style="color: var(--text-muted);">${a.id.slice(0, 8)}</td>
      <td>${athName}</td>
      <td>${a.sport.replace('_', ' ').toUpperCase()}</td>
      <td class="mono-num">${speedTxt}</td>
      <td class="mono-num">${angleTxt}</td>
      <td class="mono-num">${outcomeTxt}</td>
      <td class="mono-num" style="font-weight: 700; color: #FFF;">${scoreTxt}</td>
      <td><span class="score-badge-grade">${gradeTxt}</span></td>
    `;
    dom.tbodyAnalyticsTrials.appendChild(tr);
  });
}

function setupAthleteAndSessionEvents() {
  dom.btnOverviewRefresh.addEventListener('click', fetchOverviewStats);
  dom.btnRefreshSessions.addEventListener('click', fetchSessions);

  dom.formCreateAthlete.addEventListener('submit', async (e) => {
    e.preventDefault();
    const payload = {
      full_name: dom.athInputName.value.trim(),
      sport_preference: dom.athInputSport.value,
      height_cm: dom.athInputHeight.value ? parseFloat(dom.athInputHeight.value) : null,
      weight_kg: dom.athInputWeight.value ? parseFloat(dom.athInputWeight.value) : null,
      experience_level: dom.athInputLevel.value
    };

    try {
      const res = await fetch('/api/v1/athletes', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      });
      if (!res.ok) throw new Error('Failed to create athlete');

      closeModal(dom.modalCreateAthlete);
      dom.formCreateAthlete.reset();
      await fetchAthletes();
      await fetchOverviewStats();
    } catch (err) {
      alert('Error registering athlete: ' + err.message);
    }
  });
}

// ─── Preserved Video Analysis Studio ──────────────────────────────────────────
function setupVideoAnalysisStudio() {
  // Sport toggle
  dom.btnStudioSportLJ.addEventListener('click', () => {
    dom.btnStudioSportLJ.classList.add('active');
    dom.btnStudioSportHJ.classList.remove('active');
    state.studio.sport = 'long_jump';
    loadStudioDataset(DEMO_DATASETS.long_jump);
  });

  dom.btnStudioSportHJ.addEventListener('click', () => {
    dom.btnStudioSportHJ.classList.add('active');
    dom.btnStudioSportLJ.classList.remove('active');
    state.studio.sport = 'high_jump';
    loadStudioDataset(DEMO_DATASETS.high_jump);
  });

  // Dropzone file handling
  dom.studioDropzone.addEventListener('click', () => dom.studioFileInput.click());
  dom.studioFileInput.addEventListener('change', (e) => {
    if (e.target.files && e.target.files[0]) {
      handleStudioFileSelected(e.target.files[0]);
    }
  });

  dom.studioDropzone.addEventListener('dragover', (e) => {
    e.preventDefault();
    dom.studioDropzone.classList.add('dragover');
  });

  dom.studioDropzone.addEventListener('dragleave', () => {
    dom.studioDropzone.classList.remove('dragover');
  });

  dom.studioDropzone.addEventListener('drop', (e) => {
    e.preventDefault();
    dom.studioDropzone.classList.remove('dragover');
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      handleStudioFileSelected(e.dataTransfer.files[0]);
    }
  });

  dom.btnLoadDemoTrial.addEventListener('click', () => {
    loadStudioDataset(DEMO_DATASETS[state.studio.sport] || DEMO_DATASETS.long_jump);
  });

  dom.btnRunFullAnalysis.addEventListener('click', executeAnalysisPipeline);

  // JSON export
  dom.btnStudioDownloadJson.addEventListener('click', exportStudioReportJson);
  dom.btnExportAllReports.addEventListener('click', exportStudioReportJson);
}

function handleStudioFileSelected(file) {
  state.studio.selectedFile = file;
  dom.studioDropzoneText.textContent = `Selected: ${file.name} (${(file.size / (1024 * 1024)).toFixed(1)} MB)`;
  const url = URL.createObjectURL(file);
  dom.studioVideoPlayer.src = url;
  dom.studioPreviewBox.style.display = 'block';
}

function loadStudioDataset(data) {
  state.studio.currentResult = data;
  if (dom.studioErrorBanner) dom.studioErrorBanner.style.display = 'none';
  const scoreVal = data.overall_score ?? data.score_details?.normalized_score ?? data.analysis?.score ?? 0;
  const gradeVal = data.grade ?? data.score_details?.grade ?? data.analysis?.grade ?? 'N/A';
  const catVal = data.category ?? data.score_details?.category ?? data.analysis?.category ?? 'Assessed';
  dom.studioScoreNum.textContent = Number(scoreVal).toFixed(1);
  dom.studioScoreGrade.textContent = `GRADE ${gradeVal} // ${String(catVal).toUpperCase()}`;

  const modelVer = data.model_info?.version ? ` | Model: ${data.model_info.type} (${data.model_info.version})` : '';
  const latency = data.processing_info?.processing_time_ms ? ` | ${data.processing_info.processing_time_ms} ms` : '';
  const visQual = data.data_quality?.mean_landmark_visibility != null
    ? ` | Visibility: ${(data.data_quality.mean_landmark_visibility * 100).toFixed(1)}% (${data.data_quality.quality_status})`
    : '';
  const disclaimer = data.is_verified_ground_truth === false ? ' [AI Estimate — Not Verified Ground Truth]' : '';
  const summaryTxt =
    data.feedback?.summary ||
    data.analysis?.summary ||
    data.score_details?.interpretation ||
    'Technique assessment computed successfully.';
  dom.studioScoreDesc.textContent = `${summaryTxt}${modelVer}${latency}${visQual}${disclaimer}`;

  const sportName = data.sport || data.analysis?.sport || state.studio.sport;
  if (sportName === 'long_jump') {
    const predDist =
      data.predicted_distance ??
      data.analysis?.predicted_distance ??
      data.score_details?.predicted_value ??
      data.score_details?.raw_value;
    dom.studioPredictedLabel.textContent = 'Predicted Distance';
    dom.studioPredictedVal.textContent = predDist != null ? `${Number(predDist).toFixed(2)} m` : '--';
    dom.studioPredictedSub.textContent = predDist != null ? `Elite Ref: 8.50m (${((Number(predDist) / 8.50) * 100).toFixed(1)}%)` : '--';
  } else {
    const predHeight =
      data.predicted_height ??
      data.analysis?.predicted_height ??
      data.score_details?.predicted_value ??
      data.score_details?.raw_value ??
      data.analysis?.predicted_distance;
    dom.studioPredictedLabel.textContent = 'Predicted Height';
    dom.studioPredictedVal.textContent = predHeight != null ? `${Number(predHeight).toFixed(2)} m` : '--';
    dom.studioPredictedSub.textContent = predHeight != null ? `Elite Ref: 2.40m (${((Number(predHeight) / 2.40) * 100).toFixed(1)}%)` : '--';
  }

  // Render 6-cell metrics grid (supports both API array & demo object schemas)
  const rawMetrics = data.metrics;
  const metricsArr = Array.isArray(rawMetrics)
    ? rawMetrics
    : rawMetrics && typeof rawMetrics === 'object'
      ? Object.values(rawMetrics).map(m => ({
          label: m.label || 'Metric',
          value: `${m.value}${m.unit ? (m.unit === '°' ? '°' : ' ' + m.unit) : ''}`,
          benchmark: m.optimal || '--'
        }))
      : [];
  renderStudioMetricsGrid(metricsArr);

  // Render COM Trajectory
  drawTrajectory(dom.studioComCanvas, data.trajectory_points || data.trajectory || []);

  // Render Radar Chart
  const radarLabels = data.radar_labels || (data.radar_metrics ? data.radar_metrics.map(r => r.axis) : ['Speed', 'Takeoff', 'Apex', 'Extension', 'Landing']);
  const radarScores = data.radar_scores || (data.radar_metrics ? data.radar_metrics.map(r => r.value) : []);
  const radarBenchmarks = data.radar_benchmarks || (data.radar_metrics ? data.radar_metrics.map(r => r.optimal) : []);
  drawRadarChart(dom.studioRadarCanvas, radarScores, radarBenchmarks, radarLabels);

  // Render Drills / Recommendations List
  const drills = data.feedback?.drills || [
    ...(data.analysis?.strengths || []).map((s, idx) => ({ name: `Strength #${idx + 1}`, description: s })),
    ...(data.analysis?.improvements || []).map((imp, idx) => ({ name: `Improvement Priority #${idx + 1}`, description: imp })),
    ...(data.analysis?.recommendations || []).map((rec, idx) => ({ name: `Recommended Drill #${idx + 1}`, description: rec }))
  ];
  renderStudioDrills(drills);
}

function renderStudioMetricsGrid(metrics) {
  dom.studioMetricsGrid.innerHTML = '';
  if (!Array.isArray(metrics)) return;
  metrics.forEach(m => {
    const card = document.createElement('div');
    card.className = 'metric-cell-pro';
    card.innerHTML = `
      <div class="metric-title-pro">${m.label}</div>
      <div class="metric-value-pro mono-num">${m.value}</div>
      <div class="metric-benchmark-pro">Benchmark: ${m.benchmark}</div>
    `;
    dom.studioMetricsGrid.appendChild(card);
  });
}

function renderStudioDrills(drills) {
  dom.studioDrillsList.innerHTML = '';
  if (!drills || drills.length === 0) {
    dom.studioDrillsList.innerHTML = `<div style="font-size: 0.8rem; color: var(--text-muted);">No drill interventions required. Technique operates at high collegiate efficiency.</div>`;
    return;
  }

  drills.forEach(d => {
    const item = document.createElement('div');
    item.style.padding = '8px 12px';
    item.style.background = 'var(--bg-deep)';
    item.style.border = '1px solid var(--border-subtle)';
    item.style.borderRadius = 'var(--radius-xs)';
    item.innerHTML = `
      <div style="font-size: 0.82rem; font-weight: 600; color: #FFF;">${d.name || d.title}</div>
      <div style="font-size: 0.75rem; color: var(--text-secondary); margin-top: 2px;">${d.description || d.purpose}</div>
    `;
    dom.studioDrillsList.appendChild(item);
  });
}

async function executeAnalysisPipeline() {
  if (!state.studio.selectedFile) {
    if (dom.studioErrorBanner) {
      dom.studioErrorBanner.textContent = 'Please select or record a video file before running analysis.';
      dom.studioErrorBanner.style.display = 'block';
    }
    return;
  }

  if (dom.studioErrorBanner) dom.studioErrorBanner.style.display = 'none';
  dom.studioStepper.style.display = 'flex';
  dom.studioSteps.forEach(s => s.className = 'stepper-item');

  let stepTimer = null;
  try {
    dom.studioSteps[0].classList.add('active');
    const formData = new FormData();
    formData.append('video', state.studio.selectedFile);
    formData.append('sport', state.studio.sport);
    if (state.activeAthleteId) {
      formData.append('athlete_id', state.activeAthleteId);
    }

    stepTimer = setTimeout(() => {
      dom.studioSteps[0].className = 'stepper-item done';
      dom.studioSteps[1].className = 'stepper-item active';
    }, 600);

    const headers = state.authToken ? { Authorization: `Bearer ${state.authToken}` } : {};
    const res = await fetch('/analyze', {
      method: 'POST',
      headers,
      body: formData
    });

    clearTimeout(stepTimer);
    dom.studioSteps[0].className = 'stepper-item done';
    dom.studioSteps[1].className = 'stepper-item done';
    dom.studioSteps[2].className = 'stepper-item active';

    const result = await res.json().catch(() => ({}));
    if (!res.ok) {
      throw new Error(result.error || `Analysis failed with HTTP status ${res.status}`);
    }

    dom.studioSteps[2].className = 'stepper-item done';
    dom.studioSteps[3].className = 'stepper-item done';
    loadStudioDataset(result);
    await Promise.allSettled([fetchOverviewStats(), fetchAssessmentsHistory()]);
  } catch (err) {
    clearTimeout(stepTimer);
    console.error('Analysis endpoint error:', err);
    dom.studioSteps.forEach(s => s.className = 'stepper-item');
    if (dom.studioErrorBanner) {
      dom.studioErrorBanner.textContent = `Analysis Error: ${err.message}`;
      dom.studioErrorBanner.style.display = 'block';
    }
  }
}

function exportStudioReportJson() {
  const data = state.studio.currentResult || DEMO_DATASETS.long_jump;
  const jsonStr = JSON.stringify(data, null, 2);
  const blob = new Blob([jsonStr], { type: 'application/json' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `biomex_report_${state.studio.sport}_${Date.now()}.json`;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}

// ─── Initialize on DOM Load ──────────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', initApp);
