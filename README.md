# Blueprint Architetturale — Real-World WebAR FPS PvP (SOTA 2026)

> **Tipo di deliverable:** Ricerca Stato dell'Arte (2026), Specifica Matematica/Algoritmica Core e Blueprint Architetturale di Produzione *(zero codice applicativo in questa fase)*.  
> **Stack Target:** `WebAR / PWA` — `Three.js (WebGPURenderer + TSL)` + `ONNX Runtime Web (WebGPU EP)` + `WebRTC Binary DataChannels`.  
> **Piattaforme Target:** Smartphone **iOS Safari** e **Android Chrome** consumer moderni (**senza LiDAR obbligatorio**).  
> **Vincolo Algoritmico:** Occlusioni fisiche reali (*problema del divano*) + identificazione giocatori **100% istantanea senza calibrazione (`Z-MIF`)**.

---

## Mappa della Documentazione

| # | Documento | Contenuto Principale |
| :-: | :--- | :--- |
| **01** | [01-sota-research-and-benchmarks.md](./01-sota-research-and-benchmarks.md) | Ricerca SOTA 2026: confronto `YOLO26n-seg/pose` vs `YOLO12`/`YOLO11`/`EdgeTAM`/LiteRT, `Depth Anything V2/V3` vs WebXR Depth, `OSNet-x0.25` vs `MobileCLIP2`, letteratura Cross-Modal Visual-Inertial (*VIMPT*, *Vi-Fi*), matrice reale iOS Safari vs Android Chrome e proiezione su 4 fasce hardware. |
| **02** | [02-core-algorithm-z-mif-and-occlusion.md](./02-core-algorithm-z-mif-and-occlusion.md) | Specifica matematica & pseudocodice: omografia giroscopica 60 Hz, **Mask-Gated Hybrid Occlusion Engine** (WGSL Joint Bilateral Edge Tightening + hitbox anatomiche testa/torso/arti + depth Z-order), algoritmo **`Z-MIF`** (correlazione cinematica 3 canali + Mutual LoS + bias bussola online + Re-ID auto-bootstrapping + Hungarian + *Retroactive Track-Lock*) e invulcro realistico di accuratezza. |
| **03** | [03-system-architecture-and-webrtc.md](./03-system-architecture-and-webrtc.md) | Architettura di produzione: condivisione Zero-Copy del `GPUDevice` tra Three.js e ONNX Runtime Web (`importExternalTexture` + `Tensor.fromGpuBuffer`), topologia multi-thread, budget VRAM & GPU duty-cycle, rig armi/mani TSL + compensazione haptics iOS, specifica binaria byte-per-byte dei 5 pacchetti WebRTC, Lag Compensation, Anti-Cheat Peer-Quorum e Adaptive Thermal Governor. |
| **04** | [04-reliability-testing-and-commercial-roadmap.md](./04-reliability-testing-and-commercial-roadmap.md) | Affidabilità *"Zero-Bug"* e Go-to-Market: matrice 12 edge-case reali con fallback deterministici, architettura del Deterministic Trace Replay Harness con KPI gate bloccanti, roadmap a 4 fasi (24 settimane), percorso di upgrade opzionale PWA → App Store (**Capacitor** per CoreHaptics/UWB/LiDAR) e monetizzazione etica. |

---

## Riepilogo Budget di Sistema (Single Source of Truth)

Tutti i documenti del blueprint sono allineati sugli stessi vincoli numerici verificati per la fascia **Baseline Tier 2** (iPhone 13–16 / Android fascia media-alta):

| Parametro Critico | Target Commerciale | Budget Progettato | Margine / Note |
| :--- | :---: | :---: | :--- |
| **Rendering 3D & AR** | 60 FPS fluidi | `3,0 ms/frame` @ 60 Hz (`18,0%` GPU) | Omografia giroscopica 60 Hz tra tick CV. |
| **Inferenza CV Attiva** | `< 25 ms/tick` | **`19,3 ms/tick`** @ 20 Hz (`38,6%` GPU) | `YOLO26n-seg` (`13,5 ms`) + Bilateral (`0,5 ms`) + `Pose ROI` (`4,5 ms`) + Prep (`0,8 ms`). |
| **Duty Cycle GPU Sostenuto** | $\le 65\%$ (20–30 min) | **`62,7%`** (`626,5 ms/s`) | Include Render (`18,0%`), CV (`38,6%`), Depth 5 Hz (`5,0%`), OSNet 3 Hz (`1,1%`). |
| **VRAM GPU Totale** | `< 250 MB` (tetto WebKit iOS) | **`206,0 MB`** | `+44,0 MB` margine; profilo Low-Memory senza Depth: `134,0 MB`. |
| **Banda WebRTC Upstream** | `< 2,5 KB/s` per peer | **`1,79 KB/s`** (incl. overhead SCTP/UDP) | Telemetria `44 B` @ 20 Hz + spari `48 B` + Re-ID `80 B`. |
| **Banda WebRTC Downstream (8p)** | `< 20 KB/s` | **`~12,5 KB/s`** | Giocabile anche su 4G saturo o hotspot locale. |
| **Latenza E2E Colpo (LAN P95)** | $\le 80\text{ ms}$ | **`~58 ms`** (Mesh) / **`~74 ms`** (Star Host) | P50: `40,0 ms` (Mesh) / `52,0 ms` (Star Host). |

---

## Glossario Tecnico Rapido

- **Zero-Copy Shared `GPUDevice`:** pattern in cui `Three.js WebGPURenderer` e `ONNX Runtime Web` operano sullo stesso `GPUDevice` fisico, evitando qualsiasi copia pixel GPU→CPU→GPU.
- **Mask-Gated Anatomical Hitbox:** regola che invalida automaticamente qualsiasi keypoint stimato da `YOLO26n-pose` che cada fuori dalla maschera segmentata raffinata (impedisce di sparare attraverso divani o muri).
- **`Z-MIF` (*Zero-Calibration Multi-Modal Bayesian Identity Fusion*):** filtro Bayesiano ricorsivo con assegnazione ungherese e classe nulla $\varnothing$ che associa le sagome visive ai peer di rete senza alcuna calibrazione iniziale, fondendo correlazione cinematica Camera↔IMU, linea di vista reciproca, eventi di sparo e Re-ID online auto-appreso (`OSNet-x0.25`).
- **Retroactive Track-Lock:** buffer fino a `1,5 s` che congela un colpo sparato in fase di ambiguità *cold-start* (es. giocatori fermi e identici nei primi 2 s) e lo risolve non appena un micro-movimento, uno sparo o un peer rompe la simmetria.
- **Dual-Path ICE:** negoziazione WebRTC che tenta prima il collegamento diretto LAN (`host` mDNS) per minimizzare la latenza e scala trasparentemente su STUN/TURN edge entro `1,2 s` in caso di AP Isolation o reti 4G/5G.
- **Adaptive Quality Governor:** regolatore chiuso che monitora il drift del tempo di inferenza CV e il jitter P95 per scalare progressivamente risoluzione/frequenza prima che iOS/Android inneschino throttling termico brusco.

---

## Passo Successivo Consigliato (Quando Deciderai di Passare al Codice)

Quando vorrai iniziare lo sviluppo, imposta questa cartella (`C:\Users\duxbr\.gemini\antigravity\scratch\ar-fps-blueprint`) come workspace attivo (o crea una cartella `src/` affiancata) e avvia la **Fase 1 (PoC Single-Device)** partendo dal modulo più rischioso:
1. Bootstrap Vite + TypeScript + `Three.js WebGPURenderer` + `onnxruntime-web/webgpu` su `GPUDevice` condiviso con `importExternalTexture`.
2. Inferenza live `YOLO26n-seg` FP16 + WGSL Bilateral Edge Tightening + 5-Point Mask Gate su webcam PC e subito dopo su iPhone Safari + Android Chrome via HTTPS locale.
3. Registrazione delle prime 10 tracce `.arfps-trace` in salotto (copertura dietro divano + corsa) per bloccare i KPI della Fase 1 prima di introdurre il networking WebRTC.
