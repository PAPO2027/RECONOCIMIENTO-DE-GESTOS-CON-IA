# Reconocimiento de Gestos con IA

Aplicación web experimental para jugar piedra, papel o tijera usando la cámara y el reconocimiento de gestos de las manos con MediaPipe Tasks Vision.

## Funciones

- Reconocimiento en tiempo real de manos con MediaPipe Gesture Recognizer.
- Asociación de tres gestos con el juego: puño cerrado = Piedra, palma abierta = Papel y señal de victoria = Tijera.
- Lectura geométrica de los dedos como método de respaldo. Esta lectura es una regla programada, no una predicción adicional del modelo.
- Visualización del gesto reconocido y de la puntuación que devuelve MediaPipe cuando la clasificación proviene directamente del modelo.
- El método de respaldo no presenta un porcentaje de confianza artificial.
- Juego contra un oponente que consulta el historial de jugadas del usuario y responde a la jugada más frecuente.
- Registro de hasta 10 pruebas con comparación contra una línea base fija que siempre responde «Papel».
- Conservación local de las pruebas y del historial de jugadas mediante el almacenamiento del navegador (localStorage).
- Avisos sobre las limitaciones del reconocimiento y sobre la decisión final del usuario.

## Cómo se reconoce una jugada

El modelo integrado de MediaPipe reconoce categorías comunes como `Closed_Fist`, `Open_Palm` y `Victory`. La aplicación las relaciona con Piedra, Papel y Tijera. Si el clasificador no devuelve una de esas categorías, la aplicación puede revisar la posición de los dedos detectados para intentar clasificar la seña mediante reglas geométricas.

La puntuación de MediaPipe se muestra como confianza del modelo solo cuando la jugada procede de su clasificador. Cuando se utiliza la lectura geométrica, la interfaz indica que se trata de una clasificación por reglas y no inventa un porcentaje.

## Evaluación con 10 casos

1. Activa la cámara y espera a que la aplicación reconozca una de las tres señas.
2. Pulsa «Jugar ronda».
3. En «Gesto real que hiciste», selecciona la seña que realmente mostraste.
4. Pulsa «Guardar caso actual».
5. Repite el procedimiento con 10 pruebas reales.

La tabla compara la predicción de la aplicación con la seña real y con una línea base que siempre responde «Papel». No se deben completar pruebas con resultados inventados. Los casos se guardan en el navegador utilizado; si se cambia de navegador o se borran sus datos, no estarán disponibles allí.

## Origen del modelo y referencias

La aplicación utiliza MediaPipe Gesture Recognizer, publicado por Google. La documentación describe una arquitectura que combina detección de manos, 21 puntos de referencia por mano y clasificación de gestos.

Google indica que el modelo de puntos de referencia de la mano fue entrenado con aproximadamente 30 000 imágenes reales y modelos sintéticos renderizados sobre distintos fondos. Esto describe el modelo de puntos de referencia, no debe confundirse con afirmar que ese es el conjunto de entrenamiento exacto del clasificador de gestos.

- [Documentación oficial de Gesture Recognizer](https://developers.google.com/edge/mediapipe/solutions/vision/gesture_recognizer)
- [Ficha técnica del modelo de clasificación de gestos](https://storage.googleapis.com/mediapipe-assets/gesture_recognizer/model_card_hand_gesture_classification_with_faireness_2022.pdf)
- [Tutorial oficial para personalizar un clasificador de piedra, papel o tijera](https://developers.google.com/edge/mediapipe/solutions/customization/gesture_recognizer)

## Limitaciones

El reconocimiento puede fallar si la mano está parcialmente fuera del encuadre, si los dedos se ocultan entre sí, si hay poca iluminación, movimiento rápido o una posición difícil de interpretar. La lectura geométrica de respaldo también puede equivocarse según el ángulo y la orientación de la mano. Por eso, los resultados deben evaluarse con pruebas reales y no deben presentarse como infalibles.

El oponente utiliza reglas y el historial de jugadas; no es un segundo modelo de aprendizaje automático.

## Tecnologías

- HTML, CSS y JavaScript.
- Vite.
- MediaPipe Tasks Vision.

## Ejecutar en local

Necesitas Node.js y npm.

```bash
npm install
npm run dev
```

Para generar la versión de producción:

```bash
npm run build
```

Vite genera los archivos de producción en `dist`.

## Cámara y privacidad

El navegador solicitará permiso para acceder a la cámara. La aplicación procesa los fotogramas en el dispositivo y no contiene funciones para grabar o guardar el video. El historial y las pruebas se almacenan localmente en el navegador mediante `localStorage`. Para acceder a la cámara desde una página publicada se necesita HTTPS.

Los modelos se descargan desde recursos públicos de Google al iniciar el escáner, por lo que se necesita conexión a internet.
