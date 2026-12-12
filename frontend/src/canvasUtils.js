/**
 * BIOMEX PRO - Canvas Visualizers & Computer Vision Rendering Utilities
 * High-performance 2D Canvas rendering for:
 * 1. Center of Mass (COM) Flight Trajectory Curve
 * 2. Biomechanical Multi-Axis Radar Balance Chart
 * 3. Real-time MediaPipe Pose 33-Landmark Skeletal Overlay
 * 4. Longitudinal Progression Chart (Technique Score Evolution)
 * 5. Angular Correlation Scatter Plot
 */

// MediaPipe 33-point skeletal landmark connectivity graph
export const POSE_CONNECTIONS = [
  // Torso & Shoulders
  [11, 12], [11, 23], [12, 24], [23, 24],
  // Left Arm
  [11, 13], [13, 15], [15, 17], [15, 19], [15, 21], [17, 19],
  // Right Arm
  [12, 14], [14, 16], [16, 18], [16, 20], [16, 22], [18, 20],
  // Left Leg
  [23, 25], [25, 27], [27, 29], [27, 31], [29, 31],
  // Right Leg
  [24, 26], [26, 28], [28, 30], [28, 32], [30, 32],
  // Head & Neck
  [0, 1], [1, 2], [2, 3], [3, 7],
  [0, 4], [4, 5], [5, 6], [6, 8],
  [9, 10]
];

/**
 * Draw real-time skeletal overlay on top of video feed.
 * Highlights joint centers and bone segments with restrained sports tech aesthetics.
 */
export function drawPoseSkeleton(canvas, landmarks, options = {}) {
  if (!canvas || !landmarks || landmarks.length === 0) return;
  const ctx = canvas.getContext('2d');
  const width = canvas.width;
  const height = canvas.height;

  ctx.clearRect(0, 0, width, height);

  const boneColor = options.boneColor || '#10B981';
  const jointColor = options.jointColor || '#FFFFFF';
  const minConfidence = options.minConfidence || 0.4;

  // 1. Draw Bone Connections
  ctx.lineWidth = 2.5;
  ctx.strokeStyle = boneColor;
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';

  for (const [i, j] of POSE_CONNECTIONS) {
    const p1 = landmarks[i];
    const p2 = landmarks[j];
    if (!p1 || !p2) continue;

    const v1 = p1.visibility !== undefined ? p1.visibility : 1.0;
    const v2 = p2.visibility !== undefined ? p2.visibility : 1.0;
    if (v1 < minConfidence || v2 < minConfidence) continue;

    ctx.beginPath();
    ctx.moveTo(p1.x * width, p1.y * height);
    ctx.lineTo(p2.x * width, p2.y * height);
    ctx.stroke();
  }

  // 2. Draw Landmark Joints
  for (let i = 0; i < landmarks.length; i++) {
    const lm = landmarks[i];
    if (!lm) continue;
    const vis = lm.visibility !== undefined ? lm.visibility : 1.0;
    if (vis < minConfidence) continue;

    const x = lm.x * width;
    const y = lm.y * height;

    // Outer border ring
    ctx.beginPath();
    ctx.arc(x, y, 4, 0, 2 * Math.PI);
    ctx.fillStyle = boneColor;
    ctx.fill();

    // Inner core dot
    ctx.beginPath();
    ctx.arc(x, y, 2.5, 0, 2 * Math.PI);
    ctx.fillStyle = jointColor;
    ctx.fill();
  }
}

/**
 * Calculate 2D/3D angle in degrees between three landmarks: (A - B - C)
 * B is the joint vertex (e.g. Knee vertex between Hip and Ankle).
 */
export function calculateJointAngle(pointA, pointB, pointC) {
  if (!pointA || !pointB || !pointC) return null;

  const ab = { x: pointA.x - pointB.x, y: pointA.y - pointB.y };
  const cb = { x: pointC.x - pointB.x, y: pointC.y - pointB.y };

  const dot = ab.x * cb.x + ab.y * cb.y;
  const magAB = Math.sqrt(ab.x * ab.x + ab.y * ab.y);
  const magCB = Math.sqrt(cb.x * cb.x + cb.y * cb.y);

  if (magAB === 0 || magCB === 0) return null;

  let cosAngle = dot / (magAB * magCB);
  cosAngle = Math.max(-1.0, Math.min(1.0, cosAngle));
  return Math.round(Math.acos(cosAngle) * (180 / Math.PI));
}

/**
 * Draw Center of Mass (COM) Flight Trajectory Curve
 */
export function drawTrajectory(canvas, points) {
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();

  canvas.width = (rect.width || 600) * dpr;
  canvas.height = (rect.height || 220) * dpr;
  ctx.scale(dpr, dpr);

  const width = rect.width || 600;
  const height = rect.height || 220;

  ctx.clearRect(0, 0, width, height);

  // Background Grid
  ctx.strokeStyle = '#1E2536';
  ctx.lineWidth = 1;
  for (let x = 0; x < width; x += 40) {
    ctx.beginPath();
    ctx.moveTo(x, 0);
    ctx.lineTo(x, height);
    ctx.stroke();
  }
  for (let y = 0; y < height; y += 40) {
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(width, y);
    ctx.stroke();
  }

  // Ground Line
  const groundY = height - 28;
  ctx.strokeStyle = '#2A344A';
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(15, groundY);
  ctx.lineTo(width - 15, groundY);
  ctx.stroke();

  // Ground Labels
  ctx.fillStyle = '#64748B';
  ctx.font = '10px Inter, sans-serif';
  ctx.fillText('RUNWAY', 20, groundY + 16);
  ctx.fillText('TAKEOFF', width * 0.35, groundY + 16);
  ctx.fillText('LANDING', width - 80, groundY + 16);

  if (!points || points.length === 0) return;

  const paddingX = 35;
  const plotWidth = width - paddingX * 2;
  const plotHeight = height - 60;

  const screenPoints = points.map(pt => ({
    x: paddingX + pt.x * plotWidth,
    y: 15 + pt.y * plotHeight
  }));

  // Gradient fill under trajectory
  const gradient = ctx.createLinearGradient(0, 15, 0, groundY);
  gradient.addColorStop(0, 'rgba(16, 185, 129, 0.25)');
  gradient.addColorStop(1, 'rgba(16, 185, 129, 0.0)');

  ctx.beginPath();
  ctx.moveTo(screenPoints[0].x, groundY);
  ctx.lineTo(screenPoints[0].x, screenPoints[0].y);

  for (let i = 1; i < screenPoints.length; i++) {
    const prev = screenPoints[i - 1];
    const curr = screenPoints[i];
    const midX = (prev.x + curr.x) / 2;
    const midY = (prev.y + curr.y) / 2;
    ctx.quadraticCurveTo(prev.x, prev.y, midX, midY);
  }
  const last = screenPoints[screenPoints.length - 1];
  ctx.lineTo(last.x, last.y);
  ctx.lineTo(last.x, groundY);
  ctx.closePath();
  ctx.fillStyle = gradient;
  ctx.fill();

  // Trajectory Line
  ctx.strokeStyle = '#10B981';
  ctx.lineWidth = 2.5;
  ctx.beginPath();
  ctx.moveTo(screenPoints[0].x, screenPoints[0].y);
  for (let i = 1; i < screenPoints.length; i++) {
    const prev = screenPoints[i - 1];
    const curr = screenPoints[i];
    const midX = (prev.x + curr.x) / 2;
    const midY = (prev.y + curr.y) / 2;
    ctx.quadraticCurveTo(prev.x, prev.y, midX, midY);
  }
  ctx.stroke();

  // Peak Vertex Indicator
  let peakPt = screenPoints[0];
  for (const p of screenPoints) {
    if (p.y < peakPt.y) peakPt = p;
  }
  ctx.beginPath();
  ctx.arc(peakPt.x, peakPt.y, 4, 0, 2 * Math.PI);
  ctx.fillStyle = '#FFFFFF';
  ctx.fill();
  ctx.strokeStyle = '#10B981';
  ctx.lineWidth = 2;
  ctx.stroke();

  ctx.fillStyle = '#F1F5F9';
  ctx.font = '10px JetBrains Mono, monospace';
  ctx.fillText('APEX', peakPt.x - 12, peakPt.y - 8);
}

/**
 * Draw Biomechanical Multi-Axis Radar Balance Chart
 */
export function drawRadarChart(canvas, userScores, benchmarkScores, labels) {
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();

  canvas.width = (rect.width || 400) * dpr;
  canvas.height = (rect.height || 220) * dpr;
  ctx.scale(dpr, dpr);

  const width = rect.width || 400;
  const height = rect.height || 220;
  const centerX = width / 2;
  const centerY = height / 2;
  const radius = Math.min(centerX, centerY) - 36;

  ctx.clearRect(0, 0, width, height);

  const axes = labels || ['Speed', 'Takeoff', 'Apex', 'Extension', 'Landing'];
  const numAxes = axes.length;
  const angleStep = (Math.PI * 2) / numAxes;

  // Grid Concentric Rings
  const levels = 4;
  for (let lvl = 1; lvl <= levels; lvl++) {
    const r = (radius / levels) * lvl;
    ctx.beginPath();
    ctx.strokeStyle = '#1E2536';
    ctx.lineWidth = 1;
    for (let i = 0; i < numAxes; i++) {
      const angle = i * angleStep - Math.PI / 2;
      const x = centerX + r * Math.cos(angle);
      const y = centerY + r * Math.sin(angle);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.closePath();
    ctx.stroke();
  }

  // Spoke Lines & Labels
  ctx.fillStyle = '#94A3B8';
  ctx.font = '10px Inter, sans-serif';
  for (let i = 0; i < numAxes; i++) {
    const angle = i * angleStep - Math.PI / 2;
    const x = centerX + radius * Math.cos(angle);
    const y = centerY + radius * Math.sin(angle);

    ctx.beginPath();
    ctx.strokeStyle = '#1E2536';
    ctx.moveTo(centerX, centerY);
    ctx.lineTo(x, y);
    ctx.stroke();

    const labelRadius = radius + 18;
    const lx = centerX + labelRadius * Math.cos(angle);
    const ly = centerY + labelRadius * Math.sin(angle);
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(axes[i], lx, ly);
  }

  // Draw Benchmark Polygon (Dashed Lime / Cyan)
  if (benchmarkScores && benchmarkScores.length) {
    ctx.save();
    ctx.setLineDash([4, 4]);
    ctx.strokeStyle = '#06B6D4';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    for (let i = 0; i < numAxes; i++) {
      const angle = i * angleStep - Math.PI / 2;
      const scoreNorm = Math.min(100, Math.max(0, benchmarkScores[i] || 85)) / 100;
      const r = radius * scoreNorm;
      const x = centerX + r * Math.cos(angle);
      const y = centerY + r * Math.sin(angle);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.closePath();
    ctx.stroke();
    ctx.restore();
  }

  // Draw Athlete Actual Polygon
  if (userScores && userScores.length) {
    ctx.beginPath();
    for (let i = 0; i < numAxes; i++) {
      const angle = i * angleStep - Math.PI / 2;
      const scoreNorm = Math.min(100, Math.max(0, userScores[i] || 70)) / 100;
      const r = radius * scoreNorm;
      const x = centerX + r * Math.cos(angle);
      const y = centerY + r * Math.sin(angle);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.closePath();
    ctx.fillStyle = 'rgba(16, 185, 129, 0.22)';
    ctx.fill();
    ctx.strokeStyle = '#10B981';
    ctx.lineWidth = 2;
    ctx.stroke();

    // Data points
    for (let i = 0; i < numAxes; i++) {
      const angle = i * angleStep - Math.PI / 2;
      const scoreNorm = Math.min(100, Math.max(0, userScores[i] || 70)) / 100;
      const r = radius * scoreNorm;
      const x = centerX + r * Math.cos(angle);
      const y = centerY + r * Math.sin(angle);
      ctx.beginPath();
      ctx.arc(x, y, 3, 0, 2 * Math.PI);
      ctx.fillStyle = '#FFFFFF';
      ctx.fill();
    }
  }
}

/**
 * Draw Technique Score Progression Chart (Over Time)
 */
export function drawProgressionChart(canvas, records) {
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();

  canvas.width = (rect.width || 600) * dpr;
  canvas.height = (rect.height || 180) * dpr;
  ctx.scale(dpr, dpr);

  const width = rect.width || 600;
  const height = rect.height || 180;

  ctx.clearRect(0, 0, width, height);

  // Background Grid Lines
  ctx.strokeStyle = '#1E2536';
  ctx.lineWidth = 1;
  const padLeft = 45;
  const padRight = 20;
  const padTop = 15;
  const padBottom = 25;
  const plotW = width - padLeft - padRight;
  const plotH = height - padTop - padBottom;

  // Y-Axis markers (0, 25, 50, 75, 100)
  ctx.fillStyle = '#64748B';
  ctx.font = '10px JetBrains Mono, monospace';
  ctx.textAlign = 'right';
  [0, 50, 100].forEach(val => {
    const y = padTop + plotH - (val / 100) * plotH;
    ctx.beginPath();
    ctx.moveTo(padLeft, y);
    ctx.lineTo(width - padRight, y);
    ctx.stroke();
    ctx.fillText(`${val}`, padLeft - 6, y + 3);
  });

  if (!records || records.length === 0) {
    ctx.textAlign = 'center';
    ctx.fillStyle = '#64748B';
    ctx.font = '11px Inter, sans-serif';
    ctx.fillText('No historical assessment sessions recorded yet', width / 2, height / 2);
    return;
  }

  // Draw Trend Points
  const pts = records.map((rec, idx) => {
    const x = padLeft + (records.length === 1 ? plotW / 2 : (idx / (records.length - 1)) * plotW);
    const score = rec.score !== undefined ? rec.score : 75;
    const y = padTop + plotH - (Math.min(100, Math.max(0, score)) / 100) * plotH;
    return { x, y, score, label: rec.label || `T${idx + 1}` };
  });

  // Line
  ctx.beginPath();
  ctx.moveTo(pts[0].x, pts[0].y);
  for (let i = 1; i < pts.length; i++) {
    ctx.lineTo(pts[i].x, pts[i].y);
  }
  ctx.strokeStyle = '#10B981';
  ctx.lineWidth = 2.5;
  ctx.stroke();

  // Dots & Values
  pts.forEach(p => {
    ctx.beginPath();
    ctx.arc(p.x, p.y, 4, 0, 2 * Math.PI);
    ctx.fillStyle = '#FFFFFF';
    ctx.fill();
    ctx.strokeStyle = '#10B981';
    ctx.lineWidth = 2;
    ctx.stroke();

    ctx.fillStyle = '#F1F5F9';
    ctx.font = '10px JetBrains Mono, monospace';
    ctx.textAlign = 'center';
    const scoreStr = typeof p.score === 'number' ? p.score.toFixed(1) : `${p.score}`;
    ctx.fillText(scoreStr, p.x, p.y - 8);

    ctx.fillStyle = '#64748B';
    ctx.fillText(p.label, p.x, height - 6);
  });
}

/**
 * Draw Takeoff Angle vs Technique Score Correlation Plot for Analytics View
 */
export function drawAnglesCorrelationChart(canvas, assessments) {
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();

  const width = rect.width || 600;
  const height = rect.height || 240;
  canvas.width = width * dpr;
  canvas.height = height * dpr;
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, width, height);

  const padLeft = 48;
  const padRight = 22;
  const padTop = 18;
  const padBottom = 32;
  const plotW = width - padLeft - padRight;
  const plotH = height - padTop - padBottom;

  // Grid & axes
  ctx.strokeStyle = '#1E2536';
  ctx.lineWidth = 1;
  ctx.fillStyle = '#64748B';
  ctx.font = '10px JetBrains Mono, monospace';
  ctx.textAlign = 'right';
  [0, 50, 100].forEach(val => {
    const y = padTop + plotH - (val / 100) * plotH;
    ctx.beginPath();
    ctx.moveTo(padLeft, y);
    ctx.lineTo(width - padRight, y);
    ctx.stroke();
    ctx.fillText(`${val}`, padLeft - 6, y + 3);
  });

  const valid = (assessments || []).filter(
    a => a.metrics && a.metrics.takeoff_angle != null && a.metrics.technique_score != null
  );
  if (valid.length === 0) {
    ctx.textAlign = 'center';
    ctx.fillStyle = '#64748B';
    ctx.font = '11px Inter, sans-serif';
    ctx.fillText('No angular telemetry trials recorded yet', width / 2, height / 2);
    return;
  }

  // X-axis labels (0° to 90°)
  ctx.textAlign = 'center';
  [0, 22.5, 45, 67.5, 90].forEach(ang => {
    const x = padLeft + (ang / 90) * plotW;
    ctx.fillStyle = '#64748B';
    ctx.fillText(`${ang.toFixed(0)}°`, x, height - 10);
  });

  // Scatter points
  valid.forEach((a, i) => {
    const ang = Math.max(0, Math.min(90, Number(a.metrics.takeoff_angle)));
    const score = Math.max(0, Math.min(100, Number(a.metrics.technique_score)));
    const x = padLeft + (ang / 90) * plotW;
    const y = padTop + plotH - (score / 100) * plotH;
    const isLJ = a.sport === 'long_jump';

    ctx.beginPath();
    ctx.arc(x, y, 5.5, 0, 2 * Math.PI);
    ctx.fillStyle = isLJ ? 'rgba(16, 185, 129, 0.85)' : 'rgba(6, 182, 212, 0.85)';
    ctx.fill();
    ctx.strokeStyle = '#FFFFFF';
    ctx.lineWidth = 1.5;
    ctx.stroke();

    ctx.fillStyle = '#E2E8F0';
    ctx.font = '9px JetBrains Mono, monospace';
    ctx.fillText(`T${i + 1}: ${ang.toFixed(1)}°`, x, Math.max(12, y - 9));
  });
}
