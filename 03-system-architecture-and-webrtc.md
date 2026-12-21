# 03 — Architettura di Sistema WebAR/PWA, Pipeline Zero-Copy GPU & Protocollo WebRTC

> **Documento precedente:** [02-core-algorithm-z-mif-and-occlusion.md](./02-core-algorithm-z-mif-and-occlusion.md)  
> **Documento successivo:** [04-reliability-testing-and-commercial-roadmap.md](./04-reliability-testing-and-commercial-roadmap.md)  
> **Obiettivo:** Specificare l'architettura software di produzione che unifica grafica 3D a 60 FPS, inferenza neurale on-device senza copie CPU, networking PvP a bassissima latenza e sostenibilità termica per sessioni da 20–30 minuti su iOS Safari e Android Chrome.

---

## 1. Topologia Thread & Memoria GPU Zero-Copy

Su browser mobile (in particolare **iOS Safari / WebKit**), copiare frame video dalla GPU alla CPU tramite `canvas.getImageData()` distrugge il frame rate e raddoppia il consumo energetico. Inoltre, allocare due `GPUDevice` separati (uno per Three.js e uno per ONNX Runtime Web) impedisce la condivisione diretta dei buffer.

### 1.1 Contratto di Condivisione del `GPUDevice`
La regola architetturale vincolante è l'inizializzazione **strictly sequential** su un singolo `GPUDevice` condiviso:
1. `Three.js WebGPURenderer` negozia l'adapter e crea il `GPUDevice` con `await renderer.init()`.
2. Il device viene iniettato in ONNX Runtime Web **prima** di creare qualsiasi `InferenceSession`:
   ```typescript
   // Contratto di bootstrap Zero-Copy (ordine obbligatorio)
   const renderer = new THREE.WebGPURenderer({ antialias: true, powerPreference: 'high-performance' });
   await renderer.init();

   const sharedDevice: GPUDevice = renderer.backend.device;
   ort.env.webgpu.device = sharedDevice; // Deve precedere ogni InferenceSession.create()

   const segSession  = await ort.InferenceSession.create('/models/yolo26n-seg-fp16.onnx',  { executionProviders: ['webgpu'] });
   const poseSession = await ort.InferenceSession.create('/models/yolo26n-pose-fp16.onnx', { executionProviders: ['webgpu'] });
   ```
3. Ogni frame camera viene wrappato via `sharedDevice.importExternalTexture({ source: videoEl })` → convertito da un **WGSL Compute Shader** (`0,8 ms`) in un `GPUBuffer` FP16 NCHW (`GPUBufferUsage.STORAGE | COPY_SRC | COPY_DST`) → passato a ONNX via `ort.Tensor.fromGpuBuffer()` senza toccare la RAM CPU!
4. Le maschere raffinate e la depth map restano residenti in GPU come `GPUTexture` / `StorageBuffer` direttamente leggibili dai nodi **TSL** di Three.js. Solo i metadati compatti (~2 KB: bounding box, 17 keypoint, mediana Z, embedding 512-float) vengono letti asincronamente verso CPU (`mapAsync` con *double-buffered staging ring* per evitare stall della pipeline).

### 1.2 Architettura Multi-Thread & Isolamento

```mermaid
flowchart TD
    subgraph MAIN["Main Thread (60 Hz Render + GPU Command Submission)"]
        VID["HTMLVideoElement (getUserMedia 720p60)"] --> GPU["Shared GPUDevice (Three.js + ORT WebGPU)"]
        IMU["DeviceMotion / DeviceOrientation (60 Hz)"] --> RIG["3D Weapon / Hands Rig & Gyro Homography"]
        GPU --> TSL["Three.js WebGPURenderer + TSL Shaders"]
        RIG --> TSL
        AUD["WebAudio Procedural Sub-Bass & Spatial SFX"]
        HUD["Zero-Reflow HUD Overlay & Touch Input"]
    end

    subgraph CVW["Tracking & Z-MIF Worker (20 Hz CPU Logic)"]
        BT["ByteTrack + Kalman Ego-Compensated Tracker"]
        ZMIF["Z-MIF Bayesian Engine + Hungarian Solver"]
        RETRO["Retroactive Track-Lock Buffer (1.5s)"]
        BT --> ZMIF --> RETRO
    end

    subgraph NETW["Network & Sync Worker (WebRTC + Clock Sync)"]
        ICE["Dual-Path ICE (LAN mDNS + Edge STUN/TURN)"]
        DCU["DataChannel Unreliable (20 Hz Telemetry)"]
        DCR["DataChannel Reliable (Shots, Hits, Re-ID)"]
        REW["Lag-Compensation Rewind Buffer (200 ms)"]
        AC["Peer-Quorum Anti-Cheat Validator"]
        ICE --> DCU
        ICE --> DCR
        DCR --> REW --> AC
    end

    GPU -- "Compact Metadata Ring (< 2 KB/tick)" --> CVW
    IMU -- "60 Hz RingBuffer (SharedArrayBuffer / Transferable)" --> CVW
    CVW -- "Track Assignments & Hit Evaluations" --> MAIN
    CVW -- "20 Hz Telemetry & Shot Events" --> NETW
    NETW -- "Peer IMU Streams & Confirmed Hits" --> CVW
    NETW -- "Victim Hit Trigger (< 55 ms)" --> MAIN
```

> **Compatibilità `COOP`/`COEP` su iOS Safari:** il server PWA espone gli header `Cross-Origin-Opener-Policy: same-origin` e `Cross-Origin-Embedder-Policy: require-corp` per abilitare `SharedArrayBuffer` a latenza zero tra thread. Qualora il contesto non sia `crossOriginIsolated` (es. browser aziendale restrittivo), il bus dati scala automaticamente su `postMessage` con `ArrayBuffer` trasferibili (*zero-copy ownership transfer*) e pool pre-allocati a **zero Garbage Collection**.

---

## 2. Budget Rigorosi: VRAM (< 250 MB) & Duty Cycle GPU (~62,7%)

iOS Safari impone limiti aggressivi di memoria ai processi WebKit (un tab che supera ~350–450 MB di memoria combinata viene ricaricato silenziosamente dall'OS). Manteniamo quindi un tetto rigido **VRAM $\le 250\text{ MB}$**.

### 2.1 Tabella Allocazione VRAM (Baseline Tier 2 — Mid-High Mobile)

| Risorsa GPU | Formato / Risoluzione | Pesi Modello | Buffer Attivazioni / Texture | Totale VRAM |
| :--- | :--- | ---: | ---: | ---: |
| `YOLO26n-seg` | ONNX FP16 (`384×384`) | 6,0 MB | 22,0 MB | **28,0 MB** |
| `YOLO26n-pose` | ONNX FP16 (`256×192`, batch max 2) | 6,0 MB | 18,0 MB | **24,0 MB** |
| `Depth Anything V2 Small` | ONNX FP16 (`256×192`) | 49,0 MB | 23,0 MB | **72,0 MB** |
| `OSNet-x0.25` | ONNX FP16 (`256×128`) | 1,2 MB | 6,8 MB | **8,0 MB** |
| Scena 3D `Three.js` (Armi/Mani PBR + VFX) | Texture compresse KTX2/ASTC + Render Targets | — | 58,0 MB | **58,0 MB** |
| Camera External Pool + WGSL Staging Ring | Double-buffered `720p` + Mask Atlas `384×216` | — | 16,0 MB | **16,0 MB** |
| **TOTALE VRAM ATTIVA** | — | **62,2 MB** | **143,8 MB** | **206,0 MB** |
| *Margine di sicurezza sotto tetto iOS WebKit (`250 MB`)* | — | — | — | ***+44,0 MB*** |
| *Profilo Low-Memory (4 GB RAM: Depth disabilitata)* | — | *13,2 MB* | *120,8 MB* | ***134,0 MB*** |

### 2.2 Bilancio Temporale GPU (Duty Cycle Sostenibile per Sessioni 20–30 min)

Un errore frequente nei prototipi AR è far girare render e CV senza verificare la somma temporale al secondo (`ms × Hz ≤ 1000 ms/s`). Il nostro scheduler **time-sliced** garantisce un duty cycle medio del **`62,7%`** su dispositivi di fascia media-alta:

| Stadio Pipeline | Frequenza | Costo per Esecuzione | Tempo GPU / Secondo | % GPU |
| :--- | :---: | ---: | ---: | ---: |
| **Rendering 3D + Compositing TSL** (`Three.js WebGPURenderer`) | 60 Hz | `3,0 ms` | `180,0 ms/s` | **18,0%** |
| **CV Core Tick** (`WGSL Prep 0,8` + `YOLO26n-seg 13,5` + `Bilateral 0,5` + `Pose ROI 4,5`) | 20 Hz | `19,3 ms` | `386,0 ms/s` | **38,6%** |
| **Monocular Depth Async** (`Depth Anything V2 Small` `256×192`) | 5 Hz | `10,0 ms` | `50,0 ms/s` | **5,0%** |
| **Visual Re-ID Conditional** (`OSNet-x0.25` `256×128`) | 3 Hz | `3,5 ms` | `10,5 ms/s` | **1,1%** |
| **TOTALE GPU SOSTENUTO (Baseline Tier 2)** | — | — | **`626,5 ms/s`** | **`62,7%`** |

> **Scheduling anti-microstutter:** le esecuzioni di `Depth` (`5 Hz`) e `OSNet` (`3 Hz`) non cadono mai sullo stesso frame del tick `YOLO26` (`frame % 3 == 0` → `YOLO26`, `frame % 12 == 5` → `Depth`, `frame % 20 == 8` → `OSNet`). Il rendering 60 Hz viene sempre sottomesso ad alta priorità con omografia giroscopica fluida.

---

## 3. Pipeline Grafica 3D First-Person (`Three.js WebGPURenderer + TSL`)

Per offrire la sensazione di un FPS commerciale *AAA* sovrapposto al mondo reale:
- **Sistema Modulare Equipaggiamento (Armi, Oggetti, Mani Libere):**
  - *Disarmato:* rig procedurale di **mani/avambracci 3D** con animazioni di corsa, parata, interazione e raccolta oggetti.
  - *Armi da fuoco (Fucile d'assalto, Pistola, Cecchino, Pompa):* mesh low-poly ottimizzate (`< 15k` triangoli, texture KTX2/ASTC/BC7) con rig procedurale guidato dall'IMU 60 Hz: *weapon sway* proporzionale alla velocità angolare del polso, *breathing bob* legato alla cadenza del passo reale, *procedural spring recoil* allo sparo e animazione ricarica.
  - *Oggetti tattici / lanciabili:* scudo energetico AR, granata fumogena/EMP (traiettoria balistica 3D occlusa dalla depth map reale).
- **Stima Luce Ambientale Real-Time (Camera-Driven Relighting):** un micro-compute shader WGSL campiona una griglia `8×6` del feed camera a 5 Hz calcolando luminanza media, temperatura colore (bilanciamento del bianco della stanza vs sole esterno) e direzione dominante della luce. I parametri alimentano direttamente un nodo `TSL` sul materiale PBR dell'arma/mani, così il fucile appare illuminato naturalmente sia in salotto caldo che al parco.
- **Depth-Occluded VFX:** traccianti dei colpi, scintille d'impatto sulla sagoma e fumo leggono la `DepthTexWarped` nello shader TSL (`discard` / soft depth fade quando `vfxDepth > sceneDepth`): se spari verso un divano, il proiettile virtuale si ferma *davanti* al bracciolo; se un nemico si nasconde dietro un muro, l'esplosione dietro il muro resta correttamente occlusa.
- **Compensazione Haptics su iOS Safari:** poiché `navigator.vibrate()` è disabilitato da Apple in Safari, ogni sparo e danno ricevuto attiva in parallelo:
  - Su **Android Chrome:** pattern `navigator.vibrate([18])` (sparo) / `[40, 20, 60]` (colpo subito).
  - Su **iOS Safari (e Android):** sintesi **WebAudio** a bassissima latenza (`AudioWorklet`) con impulso *sub-bass* `55–90 Hz` (genera una micro-vibrazione fisica percepibile dallo speaker dello smartphone!) + *directional damage vignette*, micro-shake camera smorzato e audio direzionale stereo basato sull'angolo di provenienza del tiratore.

---

## 4. Architettura Multiplayer WebRTC Ultra-Low-Latency

### 4.1 Topologia Scalabile & Dual-Path ICE
- **2–4 giocatori (Casa / Duello / Squadretta):** **P2P Full Mesh** (latenza minima possibile: salto singolo diretto tra tiratore e bersaglio).
- **5–12 giocatori (Parco / Arena):** **Host-Authoritative Star** (lo smartphone Tier 1 con batteria/rete migliore funge da Host) oppure **Edge SFU Relay** (Cloudflare/LiveKit/Coturn regionale su cloud) per mantenere banda lineare $O(1)$ per client.
- **Signaling & Onboarding < 10 secondi:** Un server WebSocket ultra-leggero (es. Cloudflare Durable Objects / Fastify) gestisce solo la stanza tramite **codice 4 caratteri / QR Code / link condivisibile** per lo scambio SDP/ICE iniziale.
- **Dual-Path ICE (Superamento mDNS / AP Isolation):**
  1. Priorità assoluta ai candidati `host` LAN (con UI dedicata chiara prima della partita per guidare l'utente ad accettare *Accesso alla Rete Locale* su iOS/Android 15+).
  2. Se la negoziazione `host` fallisce entro `1,2 s` (es. AP Isolation su Wi-Fi pubblico o gioco in 4G/5G al parco), fallback trasparente su candidati `srflx` (STUN) e `relay` (TURN UDP/TLS su edge node `< 25 ms`).

### 4.2 Specifica Binaria dei Pacchetti (`ArrayBuffer` Little-Endian)

Nessun JSON nei loop di gioco (zero allocazioni GC, banda ridotta del ~85%). Ogni pacchetto è impacchettato in `DataView`:

| ID | Nome Pacchetto | Canale WebRTC | Frequenza | Dimensione Payload | Struttura Esatta dei Campi (Byte Layout) |
| :-: | :--- | :--- | :---: | :---: | :--- |
| `0x01` | `PKT_KINEMATIC_TELEMETRY` | Unreliable (`ordered: false, maxRetransmits: 0`) | **20 Hz** | **44 B** | `u8 type(1)` `u8 peerId(1)` `u16 seq(2)` `u32 tsMs(4)` `i16 headingX100(2)` `i16 pitchX100(2)` `i16 yawRateX10(2)` `i16 accelH_X100(2)` `i16 accelV_X100(2)` `u16 stepFreqX100(2)` `u8 postureFlags(1)` `u8 visCount(1)` `i16 primaryBearingX100(2)` `u16 primaryDistCm(2)` `u16 compactStepWin[8](16)` `u16 crc16(2)` |
| `0x02` | `PKT_SHOT_EVENT` | **Dual-Send** (Unreliable fast-path + Reliable guarantee) | 0–6 Hz | **48 B** | `u8 type(1)` `u8 shooterId(1)` `u16 shotSeq(2)` `u32 clientShotTs(4)` `u8 weaponId(1)` `u8 hitZone(1)` `u8 cand1Id(1)` `u8 cand1Prob(1)` `u8 cand2Id(1)` `u8 cand2Prob(1)` `u16 trackLocalId(2)` `i16 aimHeadingX100(2)` `i16 aimPitchX100(2)` `u16 estDistCm(2)` `u16 maskCovX1000(2)` `u8 reidHash8[8](8)` `u32 frameHash(4)` `i16 shooterYawRateX10(2)` `u16 depthConfX1000(2)` `u8 occlFlags(1)` `u8 rsv[7](7)` |
| `0x03` | `PKT_HIT_CONFIRM` | Reliable (`ordered: true`) | Event | **24 B** | `u8 type(1)` `u8 shooterId(1)` `u8 victimId(1)` `u8 hitZone(1)` `u16 shotSeq(2)` `u16 dmg(2)` `u16 victimHp(2)` `u32 serverTs(4)` `u8 resMode(1)` `u8 confByte(1)` `u32 stateHash(4)` `u32 rsv(4)` |
| `0x04` | `PKT_REID_SIGNATURE` | Reliable (`ordered: true`) | 0,2–0,5 Hz | **80 B** | `u8 type(1)` `u8 subjectId(1)` `u8 observerId(1)` `u8 confByte(1)` `u32 tsMs(4)` `i8 pcaEmb64[64](64)` `u8 labUpperLower[6](6)` `u16 luxHint(2)` |
| `0x05` | `PKT_CLOCK_SYNC` | Unreliable | 0,5 Hz | **20 B** | `u8 type(1)` `u8 senderId(1)` `u16 syncSeq(2)` `f64 t1ClientSendMs(8)` `f64 t2HostRecvMs(8)` |

#### Verifica Budget di Banda (Include ~28 B/pacchetto di overhead SCTP/DTLS/UDP)
- **Upstream Telemetria 20 Hz:** $(44 + 28) \times 20 = 1{,}440\text{ B/s}$
- **Upstream Spari (media combattimento 3/s):** $(48 + 28) \times 3 = 228\text{ B/s}$
- **Upstream Re-ID + Sync + Conferme:** $\approx 120\text{ B/s}$
- **Totale Upstream per Giocatore:** **`1,79 KB/s`** *(budget target `< 2,5 KB/s` rispettato con ampio margine)*
- **Totale Downstream (Partita 8 giocatori, 7 peer remoti):** **`~12,5 KB/s`** *(budget target `< 20 KB/s`, fluido anche su 4G saturo)*

---

### 4.3 Budget Latenza End-to-End (Tap Sparo → Feedback Vittima)

| Stadio | Operazione | P2P Mesh (LAN) | Star Host (LAN) | Edge SFU (4G/5G) |
| :---: | :--- | ---: | ---: | ---: |
| `T1` | Cattura Touch Input + Timestamp | `2,0 ms` | `2,0 ms` | `2,0 ms` |
| `T2` | WGSL Mask-Gated Raycast + Depth Guard + Zone Lookup (pessimo caso ROI) | `10,0 ms` | `10,0 ms` | `10,0 ms` |
| `T3` | Lookup Posteriore `Z-MIF` + Serializzazione Binaria `48 B` | `2,0 ms` | `2,0 ms` | `2,0 ms` |
| `T4` | Trasporto WebRTC One-Way (Tiratore → Destinatario/Host) | `12,0 ms` | `12,0 ms` | `28,0 ms` |
| `T5` | Verifica Lag-Rewind & Anti-Cheat + Forward Host→Vittima | `6,0 ms` | `18,0 ms` | `34,0 ms` |
| `T6` | Feedback Audio/HUD Vittima + Presentazione Frame (media 60 Hz) | `8,0 ms` | `8,0 ms` | `8,0 ms` |
| — | **TOTALE E2E (P50)** | **`40,0 ms`** | **`52,0 ms`** | **`84,0 ms`** |
| — | **TOTALE E2E (P95 con jitter Wi-Fi/rete)** | **`~58,0 ms`** | **`~74,0 ms`** | **`~115,0 ms`** |

*(Obiettivo commerciale $\le 80\text{ ms}$ P95 pienamente raggiunto in entrambe le modalità LAN!)*

---

### 4.4 Sequenza Conferma Colpo, Lag Compensation & Anti-Cheat Peer-Quorum

```mermaid
sequenceDiagram
    participant A as Tiratore A (WebGPU + Z-MIF)
    participant H as Host / Quorum Validator
    participant B as Vittima B (WebRTC Peer)

    Note over A,B: Clock Sync attivo ogni 2s (offset < 4 ms) + Telemetry 20 Hz
    A->>A: Tap SPARA (t_shot): Raycast su Mask Tight + Depth Guard
    A->>H: PKT_SHOT_EVENT (48 B, Dual-Send, cand1=B, P=0.91)
    H->>H: Rewind Buffer (t_shot - delta <= 200 ms)
    H->>H: Anti-Cheat Check (Fire-rate, Victim Alive, Kinematic Consistency)
    alt Validazione OK & P >= 0.75
        H->>B: PKT_HIT_CONFIRM (24 B, dmg, remainingHp)
        H->>A: PKT_HIT_CONFIRM (24 B, conferma hit-marker)
        B->>B: Sub-bass SFX + Vignetta Direzionale + Update HP
    else Ambiguita Cold-Start (0.45 <= P < 0.75)
        H->>H: Buffer Retroactive Track-Lock (max 1.5s)
        B-->>H: Primo movimento/sparo (PKT_KINEMATIC_TELEMETRY)
        H->>B: PKT_HIT_CONFIRM (resMode=retroactive)
        H->>A: PKT_HIT_CONFIRM (resMode=retroactive)
    end
```

#### Difesa Anti-Cheat in Architettura WebAR (Senza Server Video)
Poiché i video non vengono inviati al server (privacy + latenza zero), impediamo gli exploit lato client (es. DevTools/script che inviano `PKT_SHOT_EVENT` falsi) con **4 controlli incrociati**:
1. **Validazione Balistica & Rate-Limit Lato Host:** l'host traccia cadenza arma, munizioni residue, stato vita/respawn e *cooldown* di ricarica; qualsiasi sparo impossibile viene scartato.
2. **Coerenza Cinematica & Geografica:** lo sparo verso `victimId` deve essere coerente con i timestamp del rewind buffer (`<= 200 ms`): non è possibile colpire un giocatore che era già eliminato o in copertura totale segnalata da un terzo osservatore.
3. **Peer-Quorum su Anomalie:** in partite con $\ge 3$ giocatori, se il tiratore dichiara colpi ripetuti con `maskCoverage` o distanze incompatibili con le osservazioni dei peer vicini, la sessione marca un flag di anomalia statistica.
4. **Integrità Pacchetto & Challenge Nonce:** `frameHash` e `reidHash8` legano ogni sparo a una finestra temporale crittograficamente non replicabile (*anti-replay attack*).

---

## 5. Adaptive Thermal & Quality Governor (Stabilità 20–30 Minuti)

Le PWA non hanno accesso diretto ai sensori di temperatura della batteria (`Thermal API` non è disponibile su iOS Safari). Il nostro **Adaptive Quality Governor** misura quindi il throttling termico *indirettamente e in modo deterministico* monitorando due metriche ogni 3 secondi:
- **Drift del tempo di inferenza CV:** rapporto $r_{\text{cv}} = \text{EMA}(T_{\text{cv}}) / T_{\text{cv,baseline}}$ misurato nei primi 30 secondi di partita.
- **Jitter del Render Loop:** percentuale di frame renderizzati oltre `19,5 ms` (`P95 > 19,5 ms`).

| Livello Governor | Condizione di Trigger | Azione Automatica (Senza Interruzioni UX) | Duty Cycle GPU Target |
| :---: | :--- | :--- | :---: |
| **L0 — Ultra / Flagship** | $T_{\text{cv}} < 12\text{ ms}$, P95 render $< 16{,}8\text{ ms}$ | Render `60 FPS`, `YOLO26` `416×416` @ `25 Hz`, Depth @ `8 Hz`, DPR `1,5×` | ~55% |
| **L1 — Balanced (Default)** | Baseline Tier 2 | Render `60 FPS`, `YOLO26` `384×384` @ `20 Hz`, Depth @ `5 Hz`, DPR `1,25×` | **~62,7%** |
| **L2 — Warm Saver** | $r_{\text{cv}} > 1{,}25$ per 9 s oppure P95 $> 20\text{ ms}$ | Render `45 FPS` (o `30 FPS` su Safari 60 Hz lock), `YOLO26` `320×320` @ `15 Hz`, Depth @ `2 Hz`, DPR `1,0×`, max 1 target Pose ROI | ~42% |
| **L3 — Thermal Guard** | $r_{\text{cv}} > 1{,}55$ per 9 s oppure pressione memoria | Render `30 FPS`, `YOLO26` `320×320` @ `12 Hz`, Depth solo *on-shot*, `OSNet` @ `1 Hz`, VFX particellari ridotti | ~34% |

Il ritorno a un livello superiore (*hysteresis*) avviene solo dopo **30 secondi consecutivi** con $r_{\text{cv}} < 1{,}10$, evitando oscillazioni visive fastidiose durante il combattimento.

---
*Prosegui alla matrice completa degli edge case, alla strategia di testing deterministico e alla roadmap commerciale in [04-reliability-testing-and-commercial-roadmap.md](./04-reliability-testing-and-commercial-roadmap.md).*
