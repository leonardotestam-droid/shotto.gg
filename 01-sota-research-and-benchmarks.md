# 01 — Ricerca Stato dell'Arte (SOTA 2026) & Benchmark di Fattibilità

> **Ambito del documento:** Analisi rigorosa e aggiornata a fine 2026 delle tecnologie disponibili per realizzare un **AR FPS PvP commerciale in WebAR/PWA** su **iOS Safari** e **Android Chrome** consumer (senza LiDAR obbligatorio), con identificazione istantanea senza calibrazione.  
> **Documento successivo:** [02-core-algorithm-z-mif-and-occlusion.md](./02-core-algorithm-z-mif-and-occlusion.md)

---

## 1. Sintesi Esecutiva delle Scoperte SOTA (Dicembre 2026)

La fattibilità di un gioco AR FPS PvP commerciale direttamente in browser mobile nel 2026 ruota attorno a **tre salti tecnologici maturi** e **tre vincoli di piattaforma non aggirabili** che determinano l'architettura:

### I 3 Abilitatori Maturi (2025–2026)
1. **WebGPU cross-platform + Zero-Copy Camera:** WebGPU e `GPUDevice.importExternalTexture()` sono attivi di default sia su **Android Chrome** (Android 12+, Chrome 121+) sia su **iOS Safari**. Combinati con la condivisione del `GPUDevice` tra `Three.js WebGPURenderer` e `ONNX Runtime Web (WebGPU EP)` tramite `ort.Tensor.fromGpuBuffer()`, eliminano completamente i readback CPU→GPU→CPU del feed video.
2. **Modelli Vision End-to-End NMS-Free (`YOLO26`):** `YOLO26n-seg` e `YOLO26n-pose` eliminano la Non-Maximum Suppression (NMS) post-inferenza e il Distribution Focal Loss (DFL), riducendo latenza e varianza su GPU mobile WebGPU rispetto a YOLO11/YOLO12.
3. **Cross-Modal Visual-Inertial Tracking & Re-ID ultra-leggero:** La letteratura accademica (*VIMPT*, *Vi-Fi*) dimostra che la correlazione cinematica tra traiettorie visive e IMU smartphone permette di associare persone e dispositivi senza calibrazione visiva preventiva; accoppiata a `OSNet-x0.25` (0,2M parametri) su WebGPU, abilita un'identificazione online auto-apprendente.

### I 3 Vincoli Reali di Piattaforma (da progettare, non ignorare)
1. **Assenza di WebXR AR su iOS Safari:** Mobile Safari su iPhone/iPad continua a **non supportare** `WebXR immersive-ar` né la `WebXR Depth Sensing API` (supportati invece su Android Chrome via ARCore e su visionOS). La pipeline di occlusione deve quindi essere **WebGPU Vision-First**, non WebXR-only.
2. **Assenza di `navigator.vibrate()` e `WebNN` su iOS Safari:** Apple blocca la Vibration API su Safari (e ha chiuso anche il vecchio workaround dell'elemento `<input type="checkbox" switch>`) e non espone WebNN. Servono feedback audio/visivi compensativi in PWA e un percorso di upgrade opzionale a *thin wrapper* nativo (Capacitor) per CoreHaptics/UWB/LiDAR.
3. **Restrizioni mDNS / Local Network su WebRTC LAN:** Sia iOS Safari sia Android 15/16+ mascherano gli IP locali dietro hostname `.local` (mDNS) e richiedono permessi espliciti di rete locale per connessioni dirette LAN. È obbligatoria una strategia ICE a doppio percorso (LAN prioritario + Edge STUN/TURN fallback).

---

## 2. Matrice di Compatibilità Browser Mobile (iOS Safari vs Android Chrome)

| API / Capacità | iOS Safari (iPhone/iPad) | Android Chrome (Android 12+) | Impatto Architetturale |
| :--- | :--- | :--- | :--- |
| **WebGPU Core** | Supportato di default (Metal) | Supportato di default (Vulkan/Adreno/Mali; fallback su GPU low-end) | Backend primario FP16; obbligatorio fallback `WebGL2` tramite TSL. |
| **`importExternalTexture()`** | Supportato (zero-copy `MediaStream`) | Supportato (zero-copy `SurfaceTexture`) | Elimina copie CPU del frame camera (`< 1 ms`). |
| **`Three.js WebGPURenderer` + `TSL`** | Production-ready (compila in WGSL) | Production-ready (WGSL + fallback GLSL automatico) | Single codebase shader per rendering 3D e compositing AR. |
| **WebXR `immersive-ar` & Depth API** | **Non supportato** (solo visionOS) | **Supportato** (via ARCore CPU/GPU Depth) | Pipeline **Vision-First unificata**; Android WebXR Depth usato come *progressive enhancement*. |
| **WebNN API** | **Non supportato** | Sperimentale dietro flag (`#web-machine-learning-neural-network`) | **Escluso** dalla produzione 2026; usare ONNX Runtime WebGPU. |
| **`getUserMedia` (720p@60fps)** | Supportato (richiede `playsinline`, gesto utente) | Supportato (controllo `facingMode: environment`) | Necessario check `readyState >= HAVE_CURRENT_DATA` prima di `importExternalTexture`. |
| **`DeviceOrientation` / Bussola** | Supportato con `requestPermission()` esplicito; `webkitCompassHeading` proprietario | Supportato con `deviceorientationabsolute` | Layer astrazione sensori unificato + stima online bias magnetico indoor. |
| **`DeviceMotion` (IMU 60 Hz)** | Supportato con `requestPermission()` (gesto utente) | Supportato nativamente (richiede HTTPS) | Sorgente primaria per ego-motion e telemetria cinematica `Z-MIF` a 20 Hz. |
| **Vibration API (`navigator.vibrate`)** | **Bloccato** (workaround `switch` chiuso da Apple) | Supportato nativamente | PWA: feedback acustico sub-bass + screen shake; App Store: plugin Capacitor CoreHaptics. |
| **Screen Wake Lock (`navigator.wakeLock`)** | Supportato (W3C Baseline, anche in PWA Home) | Supportato | Impedisce spegnimento schermo durante partite da 20–30 min. |
| **WebRTC DataChannel (Unreliable/UDP)** | Supportato (migliore in Safari rispetto a `WKWebView` terzi) | Supportato pienamente | Forzare invito ad aprire in **Safari** su iOS; usare `ordered: false, maxRetransmits: 0`. |
| **WebRTC LAN / mDNS** | Permesso *Local Network Access* obbligatorio | Prompt *Nearby Devices* / restrizioni Android 15/16+ | Dual-Path ICE: priorità `host` LAN + fallback STUN/TURN edge automatico. |
| **`SharedArrayBuffer` (WASM Multi-Thread)** | Richiede header `COOP`/`COEP` rigidi; limiti memoria WebKit stretti | Supportato con `COOP`/`COEP` | Tenere VRAM totale `< 250 MB` e prevedere worker single-thread fallback. |

---

## 3. Computer Vision Real-Time in Browser: Segmentazione Sagome & Hitbox

L'esigenza centrale del gioco (*"se mi nascondo dietro un divano non possono spararmi, quando spargo possono colpirmi"*) rende inutilizzabili i semplici bounding box (che attraversano i mobili). Servono **maschere per istanza ad alta aderenza ai bordi** combinate con **keypoint anatomici**.

### Confronto Modelli SOTA 2025–2026 (Runtime WebGPU FP16)

| Modello | Architettura & Novità | Parametri / Peso ONNX FP16 | Latenza stimata Mobile WebGPU (`384×384`) | Pro chiave | Contro / Limiti | Verdetto |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`YOLO26n-seg`** | Dual-head **NMS-free end-to-end**, rimozione DFL (2025–2026) | ~2,7M / ~6 MB | **10–16 ms** (flagship: ~9 ms) | Nessun collo di bottiglia NMS su CPU; ottimo su edge; output maschere prototipo pulito | Maschera prototipo nativa `96×96` richiede edge-tightening su GPU | **SCELTO (Primario)** |
| **`YOLO26n-pose`** | End-to-end NMS-free, 17 keypoint COCO | ~2,6M / ~6 MB | **4–6 ms** su ROI `256×192` | Hitbox testa/torso/arti + stima postura "telefono alzato" | Richiede gating contro la maschera per evitare keypoint allucinati dietro ostacoli | **SCELTO (ROI-Gated)** |
| **`YOLO12n-seg`** | Attention-centric (area attention / FlashAttention style) | ~2,8M / ~6,5 MB | 16–24 ms | Ottima qualità maschera su sfondi complessi | Operatori attention meno efficienti su alcune GPU mobile WebGPU rispetto a conv pure | Alternativa A/B |
| **`YOLO11n-seg`** | CNN ottimizzata multi-task (standard 2024–2025) | ~2,9M / ~6,5 MB | 13–20 ms | Ecosistema export ONNX maturissimo | Richiede NMS post-processing; ~20–30% più lento in CPU fallback di YOLO26 | **Fallback stabile** |
| **`EdgeTAM`** | Varianti on-device di SAM 2 (RepViT + 2D Spatial Perceiver, CVPR 2025) | ~13M / ~28 MB | 45–65 ms (~15–16 FPS su iPhone 15 Pro nativo; più lento in WebGPU) | Qualità maschera cinematografica e tracking temporale promptable | Troppo pesante per girare a 20–30 Hz insieme a rendering 60 FPS e depth in browser | **Scartato per real-time** (utile solo offline per ground-truth dataset) |
| **MediaPipe / `LiteRT.js` Selfie Segmenter + Pose** | `.tflite` su WebGPU (ML Drift) / WebGL2 | ~0,25–3 MB | 6–12 ms | Ultraleggero, eccellente su telefoni di fascia bassa | Segmentazione **semantica** (fonde 2 persone vicine in un'unica blob senza separare le istanze!) | **Fallback Low-End (solo 1v1)** |

### Decisione Critica: Perché `YOLO26n-seg` + `YOLO26n-pose` (ROI-Gated)
- **Separazione delle istanze:** Se Marco e Luca corrono uno davanti all'altro, la segmentazione semantica (MediaPipe Selfie) li fonde in un'unica sagoma; l'instance segmentation (`YOLO26n-seg`) genera invece una maschera distinta per ciascun giocatore.
- **Risparmio GPU del ~60% con Pose ROI-Gated:** Eseguire `YOLO26n-pose` sull'intero frame a `640×640` spreca cicli GPU su sfondi vuoti e perde risoluzione su persone distanti 8–12 metri. Estraendo il crop ROI (`256×192`) direttamente su GPU solo per i 1–2 bersagli vicini al cono di mira (o per il bootstrap `Z-MIF`), otteniamo keypoint nitidissimi in soli `4,5 ms`.

---

## 4. Profondità Monoculare & Occlusione Fisica Senza LiDAR

Un punto chiave spesso frainteso: per sapere se un nemico è nascosto dietro un divano, **la maschera di segmentazione `YOLO26n-seg` risolve già ~90% del problema** (il divano non è classificato come `person`). Tuttavia, la profondità resta indispensabile per **tre casi d'uso professionali**:
1. **Raffinamento dei bordi di copertura:** impedire che un pixel sfocato al confine divano/spalla registri un colpo attraverso il bracciolo.
2. **Ordinamento Z tra più giocatori sovrapposti:** stabilire chi è davanti (2,5 m) e chi è dietro (5,5 m) quando due sagome si intersecano.
3. **Realismo AR 3D:** far scomparire un proiettile tracciante, una granata virtuale o una nuvola di fumo *dietro* il divano o dietro un nemico.

### Confronto Tecnologie di Profondità (2026)

| Tecnologia | Requisiti Hardware | Risoluzione / Costo GPU | Pro | Contro | Ruolo nel Sistema |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`Depth Anything V2 Small` (FP16 ONNX)** | Qualsiasi GPU WebGPU (iOS & Android) | `256×192` → **9–12 ms** (~72 MB VRAM) | Relativa estremamente pulita sui bordi dei mobili; stabile in browser (WebGPU/Transformers.js) | Profondità relativa (non metrica assoluta); troppo pesante per girare a 60 Hz | **SCELTO (Async 5 Hz + Gyro Warp)** |
| **`Depth Anything V3 Small` (`DA3-Small`)** | WebGPU (iOS & Android) | `256×192` → 11–15 ms (~85 MB VRAM) | Supporto multi-view geometry e pose implicita (ByteDance Seed 2025/2026) | Overhead leggermente superiore su WebGPU mobile rispetto a DA2-Small per pura mappa Z | Candidato upgrade v2 |
| **WebXR Depth Sensing API** | Solo **Android Chrome** con ARCore | Hardware/ARCore motion stereo (~2 ms upload texture) | Profondità metrica in metri reali quasi gratuita per la GPU | **Non esiste su iOS Safari**; qualità variabile su pareti bianche senza texture | **Progressive Enhancement Android** |
| **LiDAR (ARKit SceneDepth)** | Solo iPhone Pro (App nativa) | Nativo ~1 ms | Precisione centimetrica istantanea | Inaccessibile da Safari WebAR | Upgrade futuro via **Capacitor Native Bridge** |

### Strategia Termicamente Sostenibile: Async Depth + Gyro Reprojection
Eseguire `Depth Anything` a 30–60 Hz su smartphone causa throttling termico in meno di 3 minuti. La soluzione SOTA nel nostro blueprint è:
- Eseguire `Depth Anything V2 Small` a **`5 Hz`** (10 ms × 5 = solo **5% di duty cycle GPU**), più uno sparo *on-demand* solo se il bersaglio cambia bruscamente distanza.
- Tra un aggiornamento Depth e il successivo (200 ms), **riproiettare (warp)** la depth map a **60 Hz** in un vertex/fragment shader TSL usando la rotazione incrementale del giroscopio (`DeviceMotion`) e ancorare la scala metrica approssimata sfruttando l'altezza antropometrica media dei giocatori visibili ($H_{\text{std}} \approx 1{,}72\text{ m}$ + distanza spalle/fianchi).

---

## 5. Identificazione Giocatori Senza Calibrazione & Visual Re-ID

### 5.1 Stato dell'Arte Accademico: Cross-Modal Visual-Inertial Matching
Poiché il requisito è **100% istantaneo senza alcuna calibrazione preventiva** (nessun selfie, nessun QR code, nessuna scansione stanza), la nostra ricerca si è focalizzata sui sistemi **Visual-Inertial Multiple People Tracking (VIMPT)** e **Vision-Wireless Association**:
- ***Simultaneous Identification and Tracking of Multiple People Using Video and IMUs* (Henschel et al., CVPR):** dimostra che combinare rilevamenti video con orientamento e moto IMU tramite ottimizzazione su grafo permette l'identificazione globale anche in presenza di abiti simili e occlusioni temporanee.
- ***Vi-Fi* / *ViFiT* (MobiCom / IPSN / Rutgers):** dimostra l'associazione robusta di traiettorie visive con flussi inerziali/wireless smartphone tramite allineamento temporale (DTW / cross-correlation) e assegnazione bipartita (*Hungarian Algorithm*).
- **Vantaggio unico del nostro caso d'uso (Smartphone in mano in postura FPS):** a differenza dei paper di videosorveglianza in cui il telefono è in tasca con orientamento ignoto, nel nostro gioco AR **tutti i giocatori tengono lo smartphone davanti al petto/viso orientato lungo la propria direzione di sguardo**. Questo elimina l'ambiguità di orientamento del sensore rispetto al busto e fornisce un potentissimo filtro anti-passante (*postura smartphone alzato*).

### 5.2 Confronto Modelli Visual Re-ID Leggeri (Online Self-Bootstrapping)

Una volta che la correlazione cinematica Visivo-Inerziale blocca l'identità di un giocatore con alta confidenza ($P > 0{,}85$), un estrattore Re-ID leggero "impara" istantaneamente il suo aspetto in background per riconoscerlo anche da fermo o dopo un'occlusione dietro un divano.

| Modello Re-ID | Dimensione / Parametri | Dimensione Embedding | Latenza Mobile WebGPU (1 crop) | Idoneità al Gioco |
| :--- | :--- | :--- | :--- | :--- |
| **`OSNet-x0.25` (FP16 ONNX)** | **~0,2M params (~1,2 MB)** | 512-dim (proiettabile a 64B int8 per rete) | **2,5–3,5 ms** (`256×128`) | **SCELTO (Primario):** progettato specificamente per Re-ID multi-scala (loghi + pattern vestiti); footprint VRAM trascurabile (~8 MB). |
| **`MobileCLIP2-S0` (ONNX WebGPU)** | ~43 MB (vision encoder) | 512-dim L2-norm | 14–22 ms (`256×256`) | Ottimo per attributi semantici ("giacca rossa"), ma troppo pesante in RAM/download per coesistere con YOLO26 + Depth su Safari iOS. |
| **Istogrammi Lab/HSV Part-Based** | 0 MB (WGSL Compute) | 48 valori float/uint8 | `< 0,4 ms` | **SCELTO (Co-segnale immediato):** calcolato su torso superiore/inferiore *solo dentro la maschera*; zero download, ottimo fallback su GPU lente. |

---

## 6. Networking WebRTC Mobile & WebSLAM 6DoF

### 6.1 WebRTC DataChannel su Mobile (LAN & 4G/5G)
- **Configurazione obbligatoria per FPS:** Doppio DataChannel per ogni peer:
  1. `telemetry-unreliable` (`{ ordered: false, maxRetransmits: 0 }`) con payload binari `ArrayBuffer` a **20 Hz** (evita *head-of-line blocking* SCTP).
  2. `events-reliable` (`{ ordered: true }`) per lobby, join/leave, conferme danno/eliminazione e sincronizzazione firme Re-ID.
- **Gestione Wi-Fi Power Saving & AP Isolation:** I chip Wi-Fi mobile entrano in risparmio energetico causando picchi di jitter da 5 ms a 150 ms; il flusso regolare a 20 Hz (1 pacchetto ogni 50 ms) mantiene attivo il link radio. Se il router Wi-Fi blocca il traffico peer-to-peer (*AP Isolation*) o l'utente nega il permesso *Local Network*, il sistema scala trasparentemente su un server **TURN/SFU regionale** con overhead tipico di 15–30 ms.

### 6.2 WebSLAM 6DoF in Browser: Serve Davvero?
Abbiamo valutato framework WASM 6DoF SLAM open-source (come **AlvaAR** / OV²SLAM compilati in WebAssembly):
- **Analisi costi/benefici:** Un SLAM visivo WASM completo consuma `15–25 ms` di CPU per frame e richiede `SharedArrayBuffer` multi-thread, rischiando di saturare il budget termico e la memoria di iOS Safari.
- **Scelta ingegneristica:** Per un AR FPS dove gli oggetti virtuali principali sono **l'arma/mani in prima persona** (ancorate al viewport con inerzia IMU) e i **bersagli sono persone reali** (tracciate nel piano immagine + depth), **non è necessario un SLAM 6DoF pesante sempre attivo**. Una fusione leggera **IMU 60 Hz + compensazione ottica giroscopica (3DoF+)** costa `< 2 ms` di CPU e basta a stabilizzare tracking, warping della depth map e sway dell'arma. Un modulo WASM VIO opzionale resta previsto solo come estensione futura per piazzare oggetti statici persistenti nella stanza (es. torrette virtuali o casse munizioni sul pavimento).

---

## 7. Matrice di Fattibilità per Fascia Hardware (Budget GPU & VRAM)

Per evitare il *thermal throttling* dopo pochi minuti di gioco, il duty cycle GPU sostenuto deve rimanere **$\le 65\%$** e la VRAM sotto il tetto di sicurezza di WebKit iOS (**`< 250 MB`**).

| Fascia Dispositivo | Esempi Hardware | Risoluzione CV / Frequenza | Rendering 3D | Depth Map | Duty Cycle GPU Stimato | VRAM Attiva | Esperienza Attesa |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Tier 1 — Flagship** | iPhone 15/16/17 Pro, Galaxy S24–S26, Pixel 9/10 Pro | `YOLO26n-seg` `416×416` @ **25–30 Hz** + Pose ROI | **60 FPS** Full PBR + Tracers | DA2-Small @ **8 Hz** (o WebXR Depth su Android) | ~55% | ~206 MB | Fluida, reattiva, occlusioni nitide anche in corsa. |
| **Tier 2 — Mid-High (Target Baseline)** | iPhone 13/14/15/16, Android Snapdragon 7+/8 Gen 2 | `YOLO26n-seg` `384×384` @ **20 Hz** (interpolato 60 Hz) + Pose ROI | **60 FPS** PBR Standard | DA2-Small @ **5 Hz** + Gyro Warp | **~62,7%** | ~206 MB | Esperienza commerciale fluida; stabile 20–30 min con Governor termico. |
| **Tier 3 — Mid / Thermal Saver** | Android fascia media, dispositivi caldi (>20 min) | `YOLO26n-seg` `320×320` @ **15 Hz** + Pose ROI singolo | **45 / 30 FPS** | DA2-Small @ **2 Hz** (o solo shot-triggered) | ~38% | ~190 MB | Pienamente giocabile, temperatura sotto $41\,^\circ\text{C}$. |
| **Tier 4 — Legacy / No WebGPU** | Smartphone >4 anni, GPU Android in blacklist | `YOLO11n-seg` / LiteRT WebGL2 `256×256` @ **12 Hz** | **30 FPS** WebGL2 (stessi nodi TSL) | Disabilitata (solo mask occlusion + bbox Z-heuristic) | ~50% | ~134 MB | Modalità compatibilità di base (consigliata in 1v1). |

---

## 8. Riepilogo delle Scelte Tecnologiche Approvate per il Blueprint

1. **Zero-Copy Shared `GPUDevice`:** `Three.js WebGPURenderer` crea il device WebGPU e lo cede a `ONNX Runtime Web` (`ort.env.webgpu.device = renderer.backend.device`).
2. **Dual-Stage CV Pipeline:** `YOLO26n-seg` (NMS-free, FP16) + WGSL Bilateral Edge Tightening per le sagome/coperture, accoppiato a `YOLO26n-pose` solo sui crop ROI nel cono di mira.
3. **Hybrid Occlusion:** Maschera pixel-level raffinata (risolve coperture dietro mobili) + `Depth Anything V2 Small` asincrono a 5 Hz con riproiezione giroscopica (Z-ordering multi-giocatore e VFX 3D), potenziato da WebXR Depth su Android Chrome.
4. **Zero-Calibration Identity Engine (`Z-MIF`):** Correlazione Visivo-Inerziale + Geometria Mutua + Eventi Sparo + Auto-Bootstrapping `OSNet-x0.25` distribuito.
5. **Dual-Channel Binary WebRTC:** Unreliable 20 Hz per telemetria (`1,79 KB/s` upstream) + Reliable per hit/stato + Dual-Path ICE (LAN/Edge).

---
*Prosegui alla specifica matematica e algoritmica completa in [02-core-algorithm-z-mif-and-occlusion.md](./02-core-algorithm-z-mif-and-occlusion.md).*
