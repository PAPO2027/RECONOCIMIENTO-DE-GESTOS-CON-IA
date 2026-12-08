import { FilesetResolver, GestureRecognizer, FaceLandmarker } from "@mediapipe/tasks-vision";
import "./style.css";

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
const faceValue = $("#faceValue");
const faceDetail = $("#faceDetail");
const headValue = $("#headValue");
const headDetail = $("#headDetail");
const faceActionValue = $("#faceActionValue");
const faceActionDetail = $("#faceActionDetail");
const headModel = $("#headModel");
const customGestureInput = $("#customGestureInput");
const customGestureButton = $("#customGestureButton");
const featureInputs = [...document.querySelectorAll("[data-feature]")];
const featureCards = [...document.querySelectorAll("[data-feature-card]")];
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

const selectionSummary = $("#selectionSummary");
const selectedFeatures = new Set(featureInputs.filter(input => input.checked).map(input => input.dataset.feature));

const WASM_URL = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm";
const MODELS = {
  gesture: "https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task",
  face: "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
};

let stream = null;
let gestureRecognizer = null;
let faceLandmarker = null;
let animationId = null;
let isRunning = false;
let lastVideoTime = -1;
let lastFaceDetectionTime = 0;
let latestHandResult = { gestures: [], handednesses: [], landmarks: [] };
let latestFaceResult = { faceLandmarks: [], faceBlendshapes: [], facialTransformationMatrixes: [] };
let smoothedHeadAngles = { yaw: 0, pitch: 0, roll: 0 };
const FACE_INTERVAL_MS = 66;
const HAND_CONNECTIONS = [[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],[9,13],[13,14],[14,15],[15,16],[13,17],[17,18],[18,19],[19,20],[0,17]];
const previousHandCenters = new Map();
const moves = ["Piedra", "Papel", "Tijera"];
const counters = { Piedra: "Papel", Papel: "Tijera", Tijera: "Piedra" };
const gameHistory = [];
const testCases = [];
let currentModelMove = null;
let currentModelConfidence = 0;
let stableMove = null;
let stableMoveSince = 0;
let roundPlayed = false;
let opponentMove = null;
let lastRoundMove = null;
let lastRoundConfidence = 0;
let roundNumber = 0;
let lastSavedRound = 0;


const gestureNames = {
  Closed_Fist: "Puño cerrado",
  Open_Palm: "Mano abierta",
  Pointing_Up: "Índice levantado",
  Thumb_Down: "Pulgar abajo",
  Thumb_Up: "Pulgar arriba",
  Victory: "Señal de victoria",
  ILoveYou: "Señal te quiero"
};

function isFeatureSelected(name) { return selectedFeatures.has(name); }

function updateFeatureSelection() {
  selectedFeatures.clear();
  featureInputs.forEach(input => {
    if (input.checked) selectedFeatures.add(input.dataset.feature);
  });
  featureCards.forEach(card => {
    card.hidden = !isFeatureSelected(card.dataset.featureCard);
  });
  selectionSummary.textContent = selectedFeatures.size + (selectedFeatures.size === 1 ? " función seleccionada" : " funciones seleccionadas");
  if (!selectedFeatures.size) setMessage("Selecciona al menos una función para iniciar el escáner.", true);
  else if (!isRunning) setMessage("Configuración lista. Puedes activar una o varias funciones.");
}

featureInputs.forEach(input => input.addEventListener("change", updateFeatureSelection));
$("#selectAllFeatures").addEventListener("click", () => {
  featureInputs.forEach(input => { input.checked = true; });
  updateFeatureSelection();
});
$("#clearFeatures").addEventListener("click", () => {
  featureInputs.forEach(input => { input.checked = false; });
  updateFeatureSelection();
});
updateFeatureSelection();

function setMessage(text, isError = false) {
  message.textContent = text;
  message.style.color = isError ? "#ff8fa3" : "";
}

async function loadModels() {
  setMessage("Preparando el reconocimiento de manos...");
  appStatus.textContent = "CARGANDO MODELO DE MANOS";
  const vision = await FilesetResolver.forVisionTasks(WASM_URL);

  // El juego depende únicamente del modelo de manos. Si el modelo facial falla,
  // la cámara y el juego siguen funcionando.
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

  try {
    faceLandmarker = await FaceLandmarker.createFromOptions(vision, {
      baseOptions: { modelAssetPath: MODELS.face, delegate: "CPU" },
      runningMode: "VIDEO",
      numFaces: 1,
      outputFaceBlendshapes: true,
      outputFacialTransformationMatrixes: true
    });
    console.info("Modelo facial cargado.");
  } catch (faceError) {
    console.warn("El modelo facial no está disponible; el juego de manos seguirá activo.", faceError);
    faceLandmarker = null;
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
    await video.play();
    if (!gestureRecognizer) await loadModels();
    canvas.width = video.videoWidth || 640;
    canvas.height = video.videoHeight || 480;
    cameraStage.style.aspectRatio = canvas.width + " / " + canvas.height;
    isRunning = true;
    lastVideoTime = -1;
    lastFaceDetectionTime = 0;
    latestHandResult = { gestures: [], handednesses: [], landmarks: [] };
    latestFaceResult = { faceLandmarks: [], faceBlendshapes: [], facialTransformationMatrixes: [] };
    smoothedHeadAngles = { yaw: 0, pitch: 0, roll: 0 };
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
    // La detección de manos analiza el fotograma completo de la cámara,
    // sin depender de que el rostro esté detectado ni de su posición.
    if (isFeatureSelected("hands")) {
      latestHandResult = gestureRecognizer.recognizeForVideo(video, timestamp);
    } else {
      latestHandResult = { gestures: [], handednesses: [], landmarks: [] };
    }
    const needsFace = !!faceLandmarker && (isFeatureSelected("face") || isFeatureSelected("head") ||
      isFeatureSelected("faceActions"));
    if (needsFace && timestamp - lastFaceDetectionTime >= FACE_INTERVAL_MS) {
      latestFaceResult = faceLandmarker.detectForVideo(video, timestamp);
      lastFaceDetectionTime = timestamp;
      showFace(latestFaceResult);
    } else if (!needsFace) {
      latestFaceResult = { faceLandmarks: [], faceBlendshapes: [], facialTransformationMatrixes: [] };
    }
    showHands(latestHandResult);
    drawPoints(latestHandResult, latestFaceResult);
  }
  animationId = requestAnimationFrame(renderLoop);
}

function showHands(result) {
  const firstGesture = result.gestures?.[0]?.[0];
  const move = firstGesture && firstGesture.score >= 0.60 ? gestureToMove(firstGesture.categoryName) : null;
  currentModelMove = move;
  currentModelConfidence = firstGesture?.score || 0;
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
    const detectedSignal = modelGesture && modelGesture.score >= 0.60
      ? gestureNames[modelGesture.categoryName]
      : null;
    const customSignal = detectedSignal ? null : identifyCustomHandGesture(hand, raised);

    // Primero se muestra la seña completa; el listado de dedos queda como respaldo.
    if (detectedSignal || customSignal) return sideLabel + ": " + (detectedSignal || customSignal);
    if (raised.length) return sideLabel + ": Dedos levantados: " + raised.join(", ");
    return sideLabel + ": Ningún dedo levantado";
  });

  gestureValue.textContent = descriptions.join(" | ");
  const signalConfidences = hands.map((_, index) => {
    const top = gestures[index]?.[0];
    const label = top && gestureNames[top.categoryName];
    if (!label || top.score < 0.60) return null;
    const side = result.handednesses?.[index]?.[0]?.displayName;
    const sideLabel = side === "Left" ? "izquierda" : side === "Right" ? "derecha" : "mano";
    return sideLabel + " " + Math.round(top.score * 100) + "%";
  }).filter(Boolean);

  handDetail.textContent = hands.length + " mano(s) · " +
    (signalConfidences.length ? "Confianza de seña: " + signalConfidences.join(" / ") : "Lectura de dedos activa") +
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
  if (category === "Closed_Fist") return "Piedra";
  if (category === "Open_Palm") return "Papel";
  if (category === "Victory") return "Tijera";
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
    if (!roundPlayed) {
      gameMove.textContent = "Muestra piedra, papel o tijera";
      gameConfidence.textContent = "Esperando un gesto reconocido por el modelo";
      gameReason.textContent = "Cierra el puño para Piedra, abre la palma para Papel o muestra dos dedos para Tijera.";
      if (playButton) playButton.disabled = true;
    }
    return;
  }
  currentModelMove = move;
  currentModelConfidence = confidence;
  if (!roundPlayed) {
    gameMove.textContent = move;
    gameConfidence.textContent = "Confianza del modelo: " + Math.round(confidence * 100) + "%";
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
  currentModelMove = playerMove;
  currentModelConfidence = confidence;
  opponentMove = chooseOpponentMove();
  gameHistory.push(playerMove);
  const outcome = playerMove === opponentMove ? "Empate" :
    counters[opponentMove] === playerMove ? "Ganaste" : "La IA ganó";
  gameResult.textContent = outcome.toUpperCase();
  $("#gamePlayButton").disabled = true;
  $("#gamePlayButton").textContent = "RONDA JUGADA";
  gameOpponent.textContent = "La IA eligió: " + opponentMove + " " + ({Piedra:"✊",Papel:"✋",Tijera:"✌️"}[opponentMove]);
  gameSuggestion.textContent = gameHistory.length < 2
    ? "Sugerencia: observa cómo responde el oponente y decide tu próxima jugada."
    : "Sugerencia: la IA detectó que repites " + mostFrequentMove() +
      ". Considera cambiar tu jugada; tú decides qué mostrar.";
  gameReason.textContent = "Tu gesto fue " + playerMove.toLowerCase() +
    " y la IA eligió " + opponentMove.toLowerCase() +
    ". La IA usa el historial de tus jugadas para anticipar tu opción más frecuente.";
  gameConfidence.textContent = "Confianza del modelo en tu gesto: " + Math.round(confidence * 100) + "%";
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
    baseline,
    modelCorrect: lastRoundMove === expected,
    baselineCorrect: baseline === expected,
    confidence: Math.round(lastRoundConfidence * 100)
  };
  testCases.push(row);
  lastSavedRound = roundNumber;
  const tr = document.createElement("tr");
  [row.number, row.expected, row.detected, row.confidence + "%", row.baseline,
    row.modelCorrect ? "Sí" : "No", row.baselineCorrect ? "Sí" : "No"].forEach(value => {
    const td = document.createElement("td");
    td.textContent = value;
    tr.appendChild(td);
  });
  testRows.appendChild(tr);
  const modelErrors = testCases.filter(item => !item.modelCorrect).length;
  const baselineErrors = testCases.filter(item => !item.baselineCorrect).length;
  testSummary.textContent = testCases.length + "/10 casos · Errores de la IA: " +
    modelErrors + " · Errores de la línea base (siempre Papel): " + baselineErrors;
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

function showFace(result) {
  if (!result.faceLandmarks?.length) {
    faceValue.textContent = "Rostro no detectado";
    faceDetail.textContent = "Coloca tu rostro dentro del área de la cámara.";
    faceActionValue.textContent = "Sin actividad";
    faceActionDetail.textContent = "Se detectarán movimientos de ojos y boca.";
    headValue.textContent = "Sin datos";
    headDetail.textContent = "Se necesita detectar un rostro.";
    headModel.style.transform = "rotateX(0deg) rotateY(0deg) rotateZ(0deg)";
    return;
  }
  const categories = result.faceBlendshapes?.[0]?.categories || [];
  const scores = Object.fromEntries(categories.map(item => [item.categoryName, item.score]));
  const mouthOpen = scores.jawOpen || 0;
  const blinkLeft = scores.eyeBlinkLeft || 0;
  const blinkRight = scores.eyeBlinkRight || 0;
  const smileLeft = scores.mouthSmileLeft || 0;
  const smileRight = scores.mouthSmileRight || 0;
  const smileScore = (smileLeft + smileRight) / 2;
  faceValue.textContent = "Rostro detectado";
  faceDetail.textContent = "Malla facial activa · " + result.faceLandmarks[0].length + " puntos detectados.";


  const mouthPucker = scores.mouthPucker || 0;
  const mouthFunnel = scores.mouthFunnel || 0;
  const cheekPuff = scores.cheekPuff || 0;
  const tongueOut = scores.tongueOut || scores.tongue_out || 0;
  const actions = [];
  // Los blendshapes de MediaPipe miden por separado el cierre de cada ojo.
  // Se usan umbrales algo más tolerantes para detectar guiños reales sin
  // confundirlos con un parpadeo simultáneo.
  if (blinkLeft > 0.52 && blinkRight < 0.32) actions.push("Guiño del ojo izquierdo");
  else if (blinkRight > 0.52 && blinkLeft < 0.32) actions.push("Guiño del ojo derecho");
  else if (blinkLeft > 0.52 && blinkRight > 0.52) actions.push("Parpadeo");
  // La sonrisa se reconoce con los blendshapes mouthSmileLeft y mouthSmileRight.
  if (smileScore > 0.42 || (smileLeft > 0.58 && smileRight > 0.30) ||
      (smileRight > 0.58 && smileLeft > 0.30)) actions.push("Sonrisa detectada");
  if (tongueOut > 0.45) actions.push("Lengua afuera");
  if (mouthPucker > 0.55 || mouthFunnel > 0.58) actions.push("Labios fruncidos / gesto de beso");
  if (cheekPuff > 0.45) actions.push("Mejillas infladas");
  if (mouthOpen > 0.55) actions.push("Boca abierta");
  faceActionValue.textContent = actions.length ? actions.join(" · ") : "Sin acción destacada";
  faceActionDetail.textContent =
    "Lengua " + Math.round(tongueOut * 100) + "% · Ojo izq. " +
    Math.round(blinkLeft * 100) + "% · Ojo der. " + Math.round(blinkRight * 100) +
    "% · Sonrisa " + Math.round(smileScore * 100) + "% · Boca " +
    Math.round(mouthOpen * 100) + "% · Mejillas " + Math.round(cheekPuff * 100) + "%";
  if (isFeatureSelected("head")) updateHeadPose(result.facialTransformationMatrixes?.[0]);
  else { headValue.textContent = "Desactivado"; headDetail.textContent = "Activa Movimiento de cabeza en la configuración."; headModel.style.transform = "rotateX(0deg) rotateY(0deg) rotateZ(0deg)"; }
  if (!isFeatureSelected("face")) { faceValue.textContent = "Desactivado"; faceDetail.textContent = "Activa Rostro en la configuración."; }
  if (isFeatureSelected("faceActions")) { /* acciones faciales ya calculadas arriba */ }
  else { faceActionValue.textContent = "Desactivado"; faceActionDetail.textContent = "Activa Acciones faciales en la configuración."; }
}

function updateHeadPose(matrix) {
  const values = matrix?.data ? Array.from(matrix.data) : [];
  if (values.length < 16) {
    headValue.textContent = "Calculando orientación";
    headDetail.textContent = "Esperando la matriz facial 3D.";
    return;
  }

  // MediaPipe entrega la matriz 4x4 aplanada en orden column-major:
  // element(row, column) = values[column * 4 + row].
  // Se recuperan los nueve elementos de rotación y se elimina la escala uniforme.
  const m00 = values[0],  m01 = values[4],  m02 = values[8];
  const m10 = values[1],  m11 = values[5],  m12 = values[9];
  const m20 = values[2],  m21 = values[6],  m22 = values[10];

  const scaleX = Math.hypot(m00, m10, m20);
  const scaleY = Math.hypot(m01, m11, m21);
  const scaleZ = Math.hypot(m02, m12, m22);
  if (Math.min(scaleX, scaleY, scaleZ) < 1e-6) {
    headValue.textContent = "No se pudo calcular";
    headDetail.textContent = "La matriz de orientación no es válida.";
    return;
  }

  const r00 = m00 / scaleX;
  const r01 = m01 / scaleY;
  const r02 = m02 / scaleZ;
  const r10 = m10 / scaleX;
  const r11 = m11 / scaleY;
  const r12 = m12 / scaleZ;
  const r20 = m20 / scaleX;
  const r21 = m21 / scaleY;
  const r22 = m22 / scaleZ;

  // Descomposición Euler Z-Y-X: yaw (giro), pitch (arriba/abajo), roll (inclinación).
  const pitch = Math.asin(Math.max(-1, Math.min(1, -r12))) * 180 / Math.PI;
  const yaw = Math.atan2(r02, r22) * 180 / Math.PI;
  const roll = Math.atan2(r10, r11) * 180 / Math.PI;

  const smooth = 0.38;
  smoothedHeadAngles.yaw += (yaw - smoothedHeadAngles.yaw) * smooth;
  smoothedHeadAngles.pitch += (pitch - smoothedHeadAngles.pitch) * smooth;
  smoothedHeadAngles.roll += (roll - smoothedHeadAngles.roll) * smooth;

  const y = smoothedHeadAngles.yaw;
  const p = smoothedHeadAngles.pitch;
  const r = smoothedHeadAngles.roll;

  // La vista de cámara está reflejada horizontalmente (scaleX(-1));
  // por eso se invierte yaw para que izquierda/derecha coincidan con la vista del usuario.
  const horizontal = y > 13 ? "izquierda" : y < -13 ? "derecha" : "";
  const vertical = p < -12 ? "arriba" : p > 12 ? "abajo" : "";

  let direction = "Mirando al frente";
  if (vertical && horizontal) {
    direction = "Mirando hacia " + vertical + " y a la " + horizontal;
  } else if (vertical) {
    direction = "Mirando hacia " + vertical;
  } else if (horizontal) {
    direction = "Mirando a la " + horizontal;
  } else if (Math.abs(r) > 16) {
    direction = r > 0 ? "Cabeza inclinada a la derecha" : "Cabeza inclinada a la izquierda";
  }

  headValue.textContent = direction;
  headDetail.textContent = "Yaw " + y.toFixed(0) + "° · Pitch " + p.toFixed(0) +
    "° · Roll " + r.toFixed(0) + "°";
  headModel.style.transform =
    "rotateX(" + (-p) + "deg) rotateY(" + (-y) + "deg) rotateZ(" + (-r) + "deg)";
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

function drawPoints(handResult, faceResult) {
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
  const mesh = FaceLandmarker.FACE_LANDMARKS_TESSELATION || [];
  for (const face of (isFeatureSelected("face") ? faceResult.faceLandmarks : []) || []) {
    drawConnections(face, mesh, "rgba(110,240,185,0.42)", 1);
    for (let i = 0; i < face.length; i += 3) {
      const point = face[i];
      ctx.beginPath();
      ctx.arc(point.x * canvas.width, point.y * canvas.height, 1.7, 0, Math.PI * 2);
      ctx.fillStyle = "rgba(174,255,214,0.9)";
      ctx.fill();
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
  faceValue.textContent = "Esperando...";
  faceDetail.textContent = "La IA detectará los puntos del rostro.";
  headValue.textContent = "Esperando...";
  headDetail.textContent = "Se estimará la orientación 3D.";
  faceActionValue.textContent = "Esperando...";
  faceActionDetail.textContent = "Se analizarán movimientos de ojos y boca.";
  headModel.style.transform = "rotateX(0deg) rotateY(0deg) rotateZ(0deg)";
  setMessage("Escáner detenido. La cámara está apagada.");
}

startButton.addEventListener("click", startCamera);
gameNextButton?.addEventListener("click", resetGameRound);
$("#gamePlayButton")?.addEventListener("click", () => {
  if (!isRunning || roundPlayed || !currentModelMove) {
    setMessage("Primero activa la cámara y espera a que se reconozca Piedra, Papel o Tijera.", true);
    return;
  }
  playRound(currentModelMove, currentModelConfidence);
});
saveTestButton?.addEventListener("click", saveTestCase);

stopButton.addEventListener("click", stopCamera);
window.addEventListener("beforeunload", stopCamera);
