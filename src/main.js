import { FilesetResolver, GestureRecognizer } from "@mediapipe/tasks-vision";
import "./style.css";

// Configuración y estado de la aplicación.
const WASM_URL = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm";
const MODELS = {
  gesture: "https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task"
};
const moves = ["Piedra", "Papel", "Tijera"];
const counters = { Piedra: "Papel", Papel: "Tijera", Tijera: "Piedra" };
const gestureNames = {
  Closed_Fist: "Piedra",
  Open_Palm: "Papel",
  Victory: "Tijera",
  Thumb_Up: "Pulgar arriba",
  Thumb_Down: "Pulgar abajo",
  Pointing_Up: "Índice arriba",
  ILoveYou: "Te quiero",
  None: "Sin seña"
};
const HAND_CONNECTIONS = [
  [0,1],[1,2],[2,3],[3,4], [0,5],[5,6],[6,7],[7,8],
  [5,9],[9,10],[10,11],[11,12], [9,13],[13,14],[14,15],[15,16],
  [13,17],[17,18],[18,19],[19,20],[0,17]
];
let gestureRecognizer = null;
let stream = null;
let isRunning = false;
let animationId = null;
let lastVideoTime = -1;
let latestHandResult = { gestures: [], handednesses: [], landmarks: [] };
let currentModelMove = null;
let currentModelConfidence = 0;
let currentRecognitionMethod = "modelo";
let roundPlayed = false;
let roundNumber = 0;
let lastRoundMove = null;
let lastRoundConfidence = 0;
let lastRoundRecognitionMethod = "modelo";
let lastSavedRound = 0;
let opponentMove = null;
let gameHistory = loadStoredArray("neurovision-game-history");
let testCases = loadStoredArray("neurovision-test-cases");
let stableMove = null;
let stableMoveSince = 0;
const previousHandCenters = new Map();

function loadStoredArray(key) {
  try {
    const value = JSON.parse(localStorage.getItem(key) || "[]");
    return Array.isArray(value) ? value : [];
  } catch {
    return [];
  }
}

function persistArray(key, value) {
  try {
    localStorage.setItem(key, JSON.stringify(value));
  } catch (error) {
    console.warn("No se pudo guardar la información localmente.", error);
    setMessage("El navegador no permitió guardar los datos. Puedes seguir usando la aplicación, pero no se conservarán al cerrar.", true);
  }
}

function renderSavedTests() {
  if (!testRows || !testSummary) return;
  testRows.replaceChildren();
  testCases.forEach(row => {
    const tr = document.createElement("tr");
    [row.number, row.expected, row.detected,
      row.confidence == null ? "Sin puntuación" : row.confidence + "%",
      row.baseline, row.modelCorrect ? "Sí" : "No",
      row.baselineCorrect ? "Sí" : "No"].forEach(value => {
      const td = document.createElement("td");
      td.textContent = value;
      tr.appendChild(td);
    });
    testRows.appendChild(tr);
  });
  const modelErrors = testCases.filter(item => !item.modelCorrect).length;
  const baselineErrors = testCases.filter(item => !item.baselineCorrect).length;
  testSummary.textContent = testCases.length + "/10 casos guardados · Errores de la IA: " +
    modelErrors + " · Errores de la línea base (siempre Papel): " + baselineErrors +
    " · Los resultados se guardan en este navegador.";
}


const $ = (selector) => document.querySelector(selector);
const video = $("#camera");
const canvas = $("#overlay");
const cameraStage = $(".camera-stage");
const ctx = canvas.getContext("2d");
const startButton = $("#startButton");
const stopButton = $("#stopButton");
const placeholder = $("#placeholder");
const message = $("#message");
const appStatus = $("#appStatus");
const cameraStatus = $("#cameraStatus");
const gestureValue = $("#gestureValue");
const handDetail = $("#handDetail");
const customGestureInput = $("#customGestureInput");
const customGestureButton = $("#customGestureButton");
const gameMove = $("#gameMove");
const gameConfidence = $("#gameConfidence");
const gameReason = $("#gameReason");
const gameSuggestion = $("#gameSuggestion");
const gameOpponent = $("#gameOpponent");
const gameResult = $("#gameResult");
const gameNextButton = $("#gameNextButton");
const testExpected = $("#testExpected");
const saveTestButton = $("#saveTestButton");
const testRows = $("#testRows");
const testSummary = $("#testSummary");

const selectedFeatures = new Set(["hands"]);
function isFeatureSelected(name) { return name === "hands"; }

function setMessage(text, isError = false) {
  message.textContent = text;
  message.style.color = isError ? "#ff8fa3" : "";
}

async function loadModels() {
  setMessage("Preparando el reconocimiento de manos...");
  appStatus.textContent = "CARGANDO MODELO DE MANOS";
  const vision = await FilesetResolver.forVisionTasks(WASM_URL);
  try {
    gestureRecognizer = await GestureRecognizer.createFromOptions(vision, {
      baseOptions: { modelAssetPath: MODELS.gesture, delegate: "GPU" },
      runningMode: "VIDEO",
      numHands: 2,
      minHandDetectionConfidence: 0.45,
      minHandPresenceConfidence: 0.45,
      minTrackingConfidence: 0.45
    });
  } catch (gpuError) {
    console.warn("GPU no disponible para manos; intentando CPU.", gpuError);
    gestureRecognizer = await GestureRecognizer.createFromOptions(vision, {
      baseOptions: { modelAssetPath: MODELS.gesture, delegate: "CPU" },
      runningMode: "VIDEO",
      numHands: 2,
      minHandDetectionConfidence: 0.45,
      minHandPresenceConfidence: 0.45,
      minTrackingConfidence: 0.45
    });
  }
}

async function startCamera() {
  if (!navigator.mediaDevices?.getUserMedia) {
    setMessage("La cámara necesita HTTPS y un navegador compatible. Abre la página en Chrome y revisa los permisos.", true);
    return;
  }
  startButton.disabled = true;
  try {
    // Pedir permiso y activar la cámara antes de descargar los modelos.
    stream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: { facingMode: "user", width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 24, max: 30 } }
    });
    video.srcObject = stream;
    await new Promise((resolve, reject) => {
      if (video.readyState >= 1) return resolve();
      video.onloadedmetadata = resolve;
      video.onerror = () => reject(new Error("No se pudo cargar el video de la cámara."));
    });
    await video.play();
    if (!gestureRecognizer) await loadModels();
    canvas.width = video.videoWidth || 640;
    canvas.height = video.videoHeight || 480;
    cameraStage.style.aspectRatio = canvas.width + " / " + canvas.height;
    isRunning = true;
    lastVideoTime = -1;
    latestHandResult = { gestures: [], handednesses: [], landmarks: [] };
    previousHandCenters.clear();
    placeholder.hidden = true;
    cameraStage.classList.add("scanning");
    stopButton.disabled = false;
    cameraStatus.innerHTML = "<span></span> CÁMARA ACTIVA";
    cameraStatus.classList.add("active");
    appStatus.textContent = "JUEGO LISTO";
    setMessage("Cámara activa. Muestra una seña y pulsa JUGAR RONDA.");
    resetGameRound();
    renderLoop();
  } catch (error) {
    console.error(error);
    const reason = error.name === "NotAllowedError"
      ? "Permiso de cámara bloqueado. Pulsa el candado junto a la dirección web, permite Cámara y vuelve a intentar."
      : error.name === "NotFoundError"
        ? "No se encontró una cámara conectada."
        : error.name === "NotReadableError"
          ? "La cámara está ocupada por otra aplicación. Cierra otras apps que la usen."
          : error.name === "OverconstrainedError"
            ? "La cámara no acepta la configuración solicitada. Intenta de nuevo."
            : "No se pudo iniciar la cámara o cargar el modelo. Revisa tu conexión e inténtalo otra vez.";
    setMessage(reason, true);
    appStatus.textContent = "ERROR DE CÁMARA";
    startButton.disabled = false;
    if (stream) stream.getTracks().forEach(track => track.stop());
    stream = null;
    video.srcObject = null;
  }
}
function renderLoop() {
  if (!isRunning) return;
  if (video.readyState >= 2 && video.currentTime !== lastVideoTime) {
    lastVideoTime = video.currentTime;
    const timestamp = performance.now();
    latestHandResult = isFeatureSelected("hands")
      ? gestureRecognizer.recognizeForVideo(video, timestamp)
      : { gestures: [], handednesses: [], landmarks: [] };
    showHands(latestHandResult);
    drawPoints(latestHandResult);
  }
  animationId = requestAnimationFrame(renderLoop);
}

function showHands(result) {
  const firstGesture = result.gestures?.[0]?.[0];
  const firstHand = result.landmarks?.[0];
  // El juego utiliza siempre la predicción y la puntuación reales de MediaPipe.
  // No sustituimos una predicción débil por reglas, para no mostrar confianza inventada.
  const modelScore = typeof firstGesture?.score === "number" ? firstGesture.score : 0;
  const modelMove = firstGesture && modelScore >= 0.35
    ? gestureToMove(firstGesture.categoryName)
    : null;
  const move = modelMove;
  currentRecognitionMethod = "modelo MediaPipe";
  currentModelMove = move;
  currentModelConfidence = modelScore;
  processGameGesture(move, currentModelConfidence);

  const gestures = result.gestures || [];
  const hands = result.landmarks || [];
  if (!hands.length) {
    gestureValue.textContent = "Sin manos detectadas";
    handDetail.textContent = "Muestra una o ambas manos frente a la cámara.";
    processGameGesture(null, 0);
    return;
  }

  const descriptions = hands.map((hand, index) => {
    const raised = identifyRaisedFingers(hand);
    const side = result.handednesses?.[index]?.[0]?.displayName;
    const sideLabel = side === "Left" ? "Izquierda" : side === "Right" ? "Derecha" : "Mano";
    const modelGesture = gestures[index]?.[0];
    const gameMoveForHand = index === 0
      ? gestureToMove(modelGesture?.categoryName)
      : null;
    const detectedSignal = gameMoveForHand ||
      (modelGesture && modelGesture.score >= 0.45 ? gestureNames[modelGesture.categoryName] : null);
    const customSignal = detectedSignal ? null : identifyCustomHandGesture(hand, raised);

    // Primero se muestra la seña completa; el listado de dedos queda como respaldo.
    if (detectedSignal || customSignal) return sideLabel + ": " + (detectedSignal || customSignal);
    if (raised.length) return sideLabel + ": Dedos levantados: " + raised.join(", ");
    return sideLabel + ": Ningún dedo levantado";
  });

  gestureValue.textContent = descriptions.join(" | ");
  const signalConfidences = hands.map((_, index) => {
    const top = gestures[index]?.[0];
    const label = top && (gestureNames[top.categoryName] || gestureToMove(top.categoryName));
    if (!label || top.score < 0.35) return null;
    const side = result.handednesses?.[index]?.[0]?.displayName;
    const sideLabel = side === "Left" ? "izquierda" : side === "Right" ? "derecha" : "mano";
    return sideLabel + " " + Math.round(top.score * 100) + "% (" + (gestureNames[top.categoryName] || top.categoryName) + ")";
  }).filter(Boolean);

  handDetail.textContent = hands.length + " mano(s) · " +
    (signalConfidences.length ? "Puntuación de confianza MediaPipe: " + signalConfidences.join(" / ") : "MediaPipe no entregó una puntuación de gesto en este cuadro") +
    " · " + getHandMovement(hands, result.handednesses || []);
}

function distance3D(a, b) {
  return Math.hypot(
    a.x - b.x,
    a.y - b.y,
    (a.z || 0) - (b.z || 0)
  );
}

function gestureToMove(category) {
  if (category === "Closed_Fist" || category === "Fist") return "Piedra";
  if (category === "Open_Palm" || category === "Open Hand") return "Papel";
  if (category === "Victory" || category === "V_SIGN") return "Tijera";
  return null;
}

// Respaldo: clasifica las tres señas por los dedos extendidos.
// Piedra = puño; Papel = palma abierta; Tijera = índice y medio.
function inferRPSFromFingers(raised) {
  if (!Array.isArray(raised)) return null;
  const fingers = new Set(raised);
  const index = fingers.has("índice");
  const middle = fingers.has("medio");
  const ring = fingers.has("anular");
  const pinky = fingers.has("meñique");
  const thumb = fingers.has("pulgar");

  if (!index && !middle && !ring && !pinky && !thumb) return "Piedra";
  if (index && middle && !ring && !pinky) return "Tijera";
  if (raised.length >= 4) return "Papel";
  return null;
}

function chooseOpponentMove() {
  if (!gameHistory.length) return moves[Math.floor(Math.random() * moves.length)];
  const counts = Object.fromEntries(moves.map(move => [move, 0]));
  gameHistory.forEach(move => counts[move]++);
  const mostPlayed = moves.reduce((best, move) => counts[move] > counts[best] ? move : best, moves[0]);
  return counters[mostPlayed];
}

function processGameGesture(move, confidence) {
  if (!gameMove) return;
  const playButton = $("#gamePlayButton");
  if (!move) {
    currentModelMove = null;
    // Después de la primera ronda, el botón queda disponible para volver a intentar.
    // Si no hay una seña válida al pulsarlo, se muestra un aviso sin bloquear el botón.
    if (playButton) playButton.disabled = !roundPlayed;
    if (!roundPlayed) {
      gameMove.textContent = "Muestra piedra, papel o tijera";
      gameConfidence.textContent = confidence > 0
        ? "Puntuación de confianza MediaPipe: " + Math.round(confidence * 100) + "%. No alcanza el mínimo para aceptar el gesto."
        : "MediaPipe todavía no entrega una puntuación: centra tu mano frente a la cámara.";
      gameReason.textContent = "El juego solo acepta una predicción de MediaPipe de al menos 35%. Intenta mostrar claramente piedra, papel o tijera.";
    }
    return;
  }
  currentModelMove = move;
  currentModelConfidence = confidence;
  if (roundPlayed) {
    if (playButton) {
      playButton.disabled = false;
      playButton.textContent = "JUGAR OTRA RONDA";
    }
    return;
  }
  if (!roundPlayed) {
    gameMove.textContent = move;
    gameConfidence.textContent = "Puntuación de confianza MediaPipe: " + Math.round(confidence * 100) + "%";
    gameReason.textContent = "MediaPipe reconoce " + ({Piedra:"un puño cerrado", Papel:"una palma abierta", Tijera:"dos dedos en V"}[move]) +
      ". Cuando estés listo, pulsa JUGAR RONDA.";
    if (playButton) playButton.disabled = false;
  }
}
function playRound(playerMove, confidence) {
  if (roundPlayed) return;
  roundPlayed = true;
  roundNumber++;
  lastRoundMove = playerMove;
  lastRoundConfidence = confidence;
  lastRoundRecognitionMethod = currentRecognitionMethod;
  currentModelMove = playerMove;
  currentModelConfidence = confidence;
  opponentMove = chooseOpponentMove();
  gameHistory.push(playerMove);
  persistArray("neurovision-game-history", gameHistory);
  const outcome = playerMove === opponentMove ? "Empate" :
    counters[opponentMove] === playerMove ? "Ganaste" : "Perdiste";
  gameResult.textContent = outcome.toUpperCase();
  const roundOutcome = $("#roundOutcome");
  if (roundOutcome) {
    roundOutcome.textContent = outcome.toUpperCase();
    roundOutcome.dataset.outcome = outcome === "Ganaste" ? "win" : outcome === "Perdiste" ? "lose" : "draw";
  }
  $("#gamePlayButton").disabled = false;
  $("#gamePlayButton").textContent = "JUGAR OTRA RONDA";
  gameOpponent.textContent = "La IA eligió: " + opponentMove + " " + ({Piedra:"✊",Papel:"✋",Tijera:"✌️"}[opponentMove]);
  const aiSymbol = $("#aiChoiceSymbol");
  const aiChoice = $("#aiChoiceName");
  if (aiSymbol) aiSymbol.textContent = {Piedra:"✊",Papel:"✋",Tijera:"✌️"}[opponentMove];
  if (aiChoice) aiChoice.textContent = opponentMove;
  gameSuggestion.textContent = gameHistory.length < 2
    ? "Sugerencia: observa cómo responde el oponente y decide tu próxima jugada."
    : "Sugerencia: la IA detectó que repites " + mostFrequentMove() +
      ". Considera cambiar tu jugada; tú decides qué mostrar.";
  gameReason.textContent = "Tu gesto fue " + playerMove.toLowerCase() +
    " y la IA eligió " + opponentMove.toLowerCase() +
    ". La IA usa el historial de tus jugadas para anticipar tu opción más frecuente.";
  gameConfidence.textContent = currentRecognitionMethod === "lectura de dedos"
    ? "Clasificación por reglas de posición de dedos; no es una confianza del modelo."
    : "Confianza del modelo MediaPipe en tu gesto: " + Math.round(confidence * 100) + "%";
}

function mostFrequentMove() {
  const counts = Object.fromEntries(moves.map(move => [move, 0]));
  gameHistory.forEach(move => counts[move]++);
  return moves.reduce((best, move) => counts[move] > counts[best] ? move : best, moves[0]).toLowerCase();
}

function resetGameRound() {
  roundPlayed = false;
  stableMove = null;
  stableMoveSince = 0;
  gameResult.textContent = isRunning ? "Esperando siguiente ronda" : "Partida detenida";
  gameOpponent.textContent = isRunning ? "La IA aún no ha elegido" : "Oponente en espera";
  if ($("#aiChoiceSymbol")) $("#aiChoiceSymbol").textContent = "🤖";
  if ($("#aiChoiceName")) $("#aiChoiceName").textContent = "AÚN SIN ELECCIÓN";
  const roundOutcome = $("#roundOutcome");
  if (roundOutcome) {
    roundOutcome.textContent = "ESPERANDO RESULTADO";
    roundOutcome.dataset.outcome = "waiting";
  }
  gameSuggestion.textContent = isRunning
    ? "Muestra un gesto estable frente a la cámara. La sugerencia aparecerá después de una ronda."
    : "No hay sugerencia porque la cámara está apagada.";
  gameMove.textContent = isRunning ? "Esperando gesto..." : "Cámara apagada";
  gameConfidence.textContent = isRunning ? "Sin porcentaje hasta reconocer una seña" : "Sin cámara no hay porcentaje ni sugerencia.";
  gameReason.textContent = isRunning ? "Muestra un gesto claro y pulsa JUGAR RONDA para revelar la elección de la IA." : "Activa la cámara para iniciar una ronda.";
  const playButton = $("#gamePlayButton");
  if (playButton) { playButton.disabled = !isRunning || !currentModelMove; playButton.textContent = "JUGAR RONDA"; }
}

function saveTestCase() {
  if (!lastRoundMove || !roundPlayed) {
    testSummary.textContent = "Primero completa una ronda reconocida por la cámara.";
    return;
  }
  if (lastSavedRound === roundNumber) {
    testSummary.textContent = "Ya guardaste esta ronda. Realiza una nueva jugada para registrar otro caso.";
    return;
  }
  if (testCases.length >= 10) {
    testSummary.textContent = "Ya guardaste los 10 casos. Puedes revisar la comparación.";
    return;
  }
  const expected = testExpected.value;
  const baseline = "Papel";
  const row = {
    number: testCases.length + 1,
    expected,
    detected: lastRoundMove,
    recognitionMethod: lastRoundRecognitionMethod,
    baseline,
    modelCorrect: lastRoundMove === expected,
    baselineCorrect: baseline === expected,
    confidence: lastRoundRecognitionMethod === "modelo MediaPipe"
      ? Math.round(lastRoundConfidence * 100)
      : null,
    recordedAt: new Date().toISOString()
  };
  testCases.push(row);
  persistArray("neurovision-test-cases", testCases);
  lastSavedRound = roundNumber;
  renderSavedTests();
  testSummary.textContent = testCases.length + "/10 casos guardados · Errores de la IA: " +
    testCases.filter(item => !item.modelCorrect).length +
    " · Errores de la línea base (siempre Papel): " +
    testCases.filter(item => !item.baselineCorrect).length +
    " · Los resultados se guardan en este navegador.";
}

function angleAtJoint(a, joint, c) {
  const ax = a.x - joint.x;
  const ay = a.y - joint.y;
  const az = (a.z || 0) - (joint.z || 0);
  const cx = c.x - joint.x;
  const cy = c.y - joint.y;
  const cz = (c.z || 0) - (joint.z || 0);
  const denominator = Math.hypot(ax, ay, az) * Math.hypot(cx, cy, cz);
  if (!denominator) return 0;
  const cosine = Math.max(-1, Math.min(1, (ax * cx + ay * cy + az * cz) / denominator));
  return Math.acos(cosine) * 180 / Math.PI;
}

function identifyRaisedFingers(hand) {
  if (!hand || hand.length < 21) return [];

  const raised = [];
  const extendedFinger = (mcp, pip, dip, tip) => {
    const jointAngle = angleAtJoint(hand[mcp], hand[pip], hand[dip]);
    const tipReach = distance3D(hand[0], hand[tip]);
    const pipReach = distance3D(hand[0], hand[pip]);
    return jointAngle > 150 && tipReach > pipReach + 0.015;
  };

  // El pulgar se evalúa por su apertura respecto al índice y su extensión.
  const thumbAngle = angleAtJoint(hand[2], hand[3], hand[4]);
  const thumbSpread = distance3D(hand[4], hand[5]) > distance3D(hand[3], hand[5]) + 0.02;
  const thumbReach = distance3D(hand[0], hand[4]) > distance3D(hand[0], hand[3]) + 0.01;
  if (thumbAngle > 135 && thumbSpread && thumbReach) raised.push("pulgar");

  if (extendedFinger(5, 6, 7, 8)) raised.push("índice");
  if (extendedFinger(9, 10, 11, 12)) raised.push("medio");
  if (extendedFinger(13, 14, 15, 16)) raised.push("anular");
  if (extendedFinger(17, 18, 19, 20)) raised.push("meñique");

  return raised;
}

function identifyCustomHandGesture(hand, raised) {
  const fingers = new Set(raised);
  const has = name => fingers.has(name);
  const thumbIndexTouching = distance3D(hand[4], hand[8]) < 0.055;

  // Señas geométricas adicionales basadas en los puntos de la mano.
  if (thumbIndexTouching &&
      ["medio", "anular", "meñique"].filter(has).length >= 2) {
    return "Señal OK";
  }
  if (has("índice") && has("meñique") && !has("medio") && !has("anular")) {
    return "Señal rock";
  }
  if (has("índice") && has("medio") && !has("anular") && !has("meñique")) {
    return "Señal de paz";
  }
  if (raised.length === 3) return "Tres dedos levantados";
  if (raised.length === 4) return "Cuatro dedos levantados";
  if (raised.length === 5) return "Mano abierta";
  return null;
}

function getHandMovement(hands, handednesses) {
  let label = "Movimiento estable";
  const current = new Set();
  hands.forEach((hand, index) => {
    if (!hand?.length) return;
    const side = handednesses[index]?.[0]?.categoryName || "mano-" + index;
    current.add(side);
    const wrist = hand[0];
    const old = previousHandCenters.get(side);
    if (old) {
      const dx = wrist.x - old.x;
      const dy = wrist.y - old.y;
      if (Math.hypot(dx, dy) > 0.012) {
        if (Math.abs(dx) > Math.abs(dy)) label = dx > 0 ? "Movimiento a la derecha" : "Movimiento a la izquierda";
        else label = dy > 0 ? "Movimiento hacia abajo" : "Movimiento hacia arriba";
      }
    }
    previousHandCenters.set(side, { x: wrist.x, y: wrist.y });
  });
  for (const key of previousHandCenters.keys()) if (!current.has(key)) previousHandCenters.delete(key);
  return label;
}

function drawConnections(points, connections, color, width) {
  if (!connections?.length) return;
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  ctx.lineCap = "round";
  for (const link of connections) {
    const a = points[link.start ?? link[0]];
    const b = points[link.end ?? link[1]];
    if (!a || !b) continue;
    ctx.beginPath();
    ctx.moveTo(a.x * canvas.width, a.y * canvas.height);
    ctx.lineTo(b.x * canvas.width, b.y * canvas.height);
    ctx.stroke();
  }
}

function drawPoints(handResult) {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  for (const hand of handResult.landmarks || []) {
    drawConnections(hand, HAND_CONNECTIONS, "rgba(190,145,255,0.98)", 4);
    for (const point of hand) {
      ctx.beginPath();
      ctx.arc(point.x * canvas.width, point.y * canvas.height, 4.5, 0, Math.PI * 2);
      ctx.fillStyle = "#a879ff";
      ctx.fill();
      ctx.strokeStyle = "#f4eaff";
      ctx.lineWidth = 1.5;
      ctx.stroke();
    }
  }
}

async function loadCustomGestureModel(file) {
  try {
    setMessage("Cargando modelo personalizado de señas...");
    const vision = await FilesetResolver.forVisionTasks(WASM_URL);
    const modelAssetBuffer = new Uint8Array(await file.arrayBuffer());
    const recognizer = await GestureRecognizer.createFromOptions(vision, {
      baseOptions: { modelAssetBuffer, delegate: "GPU" },
      runningMode: "VIDEO",
      numHands: 2
    });
    gestureRecognizer = recognizer;
    handDetail.textContent = "Modelo de señas personalizado activo: " + file.name;
    setMessage("Modelo de señas cargado correctamente.");
  } catch (error) {
    console.error(error);
    setMessage("Archivo no compatible. Necesitas un modelo .task preparado para MediaPipe Gesture Recognizer.", true);
  }
}

function stopCamera() {
  isRunning = false;
  if (animationId) cancelAnimationFrame(animationId);
  animationId = null;
  if (stream) stream.getTracks().forEach(track => track.stop());
  stream = null;
  video.srcObject = null;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  previousHandCenters.clear();
  placeholder.hidden = false;
  cameraStage.classList.remove("scanning");
  startButton.disabled = false;
  stopButton.disabled = true;
  cameraStatus.innerHTML = "<span></span> CÁMARA APAGADA";
  cameraStatus.classList.remove("active");
  appStatus.textContent = "SISTEMA EN ESPERA";
  gestureValue.textContent = "Esperando...";
  handDetail.textContent = "La IA identificará dedos y gestos.";
  gameMove.textContent = "Cámara apagada";
  currentModelMove = null;
  currentModelConfidence = 0;
  $("#gamePlayButton").disabled = true;
  $("#gamePlayButton").textContent = "JUGAR RONDA";
  gameConfidence.textContent = "Sin cámara no hay porcentaje ni sugerencia.";
  gameReason.textContent = "Activa la cámara para iniciar una ronda.";
  gameSuggestion.textContent = "No se muestra ninguna sugerencia porque no hay entrada visual.";
  gameOpponent.textContent = "Oponente en espera";
  gameResult.textContent = "Partida detenida";
  resetGameRound();
  setMessage("Escáner detenido. La cámara está apagada.");
}

renderSavedTests();
lastSavedRound = 0;

startButton.addEventListener("click", startCamera);
gameNextButton?.addEventListener("click", resetGameRound);
$("#gamePlayButton")?.addEventListener("click", () => {
  if (!isRunning) {
    setMessage("Primero activa la cámara para jugar.", true);
    return;
  }
  if (!currentModelMove) {
    setMessage("No hay una seña válida en este momento. Muestra Piedra, Papel o Tijera y vuelve a pulsar el botón.", true);
    // No se desactiva: puedes volver a intentarlo cuando la cámara reconozca tu mano.
    $("#gamePlayButton").disabled = false;
    return;
  }

  // Una pulsación equivale a una ronda. Al terminar, otra pulsación inicia la siguiente.
  if (roundPlayed) {
    roundPlayed = false;
    gameResult.textContent = "Preparando nueva ronda...";
    gameOpponent.textContent = "La IA está esperando tu siguiente jugada";
    gameSuggestion.textContent = "Nueva ronda: muestra tu gesto y pulsa el botón para jugar.";
    const roundOutcome = $("#roundOutcome");
    if (roundOutcome) {
      roundOutcome.textContent = "ESPERANDO RESULTADO";
      roundOutcome.dataset.outcome = "waiting";
    }
  }
  playRound(currentModelMove, currentModelConfidence);
});
saveTestButton?.addEventListener("click", saveTestCase);

stopButton.addEventListener("click", stopCamera);
window.addEventListener("beforeunload", stopCamera);
