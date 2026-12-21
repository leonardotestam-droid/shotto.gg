# 04 — Affidabilità "Production-Grade", Testing Deterministico & Roadmap Commerciale

> **Documento precedente:** [03-system-architecture-and-webrtc.md](./03-system-architecture-and-webrtc.md)  
> **Indice del progetto:** [README.md](./README.md)  
> **Obiettivo:** Definire come trasformare l'architettura in un **prodotto commerciale stabile, testabile e privo di bug bloccanti**, coprendo edge case reali, CI/testing deterministico, strategia di lancio PWA → App Store e monetizzazione.

---

## 1. Matrice Completa Edge Case & Strategie di Mitigazione

Un gioco AR nel mondo reale fallisce raramente "in laboratorio": fallisce in salotti poco illuminati, in parchi pieni di estranei o sui router Wi-Fi di casa. Ogni scenario di errore deve avere un fallback deterministico previsto a livello di architettura:

| Categoria | Edge Case Reale | Impatto Senza Mitigazione | Mitigazione Ingegneristica & Fallback |
| :--- | :--- | :--- | :--- |
| **Luce & Ottica** | **Scarsa luminosità (`< 20 lux`)** | Maschere `YOLO26` rumorose, crollo colore Lab | WGSL adaptive exposure/gamma pre-pass prima di `YOLO26`; riduzione peso `S_Lab` e priorità a `S_kin` (IMU immune alla luce); badge HUD discreto *"Ambiente poco illuminato"*. |
| **Luce & Ottica** | **Controluce forte (finestra/sole alle spalle)** | Sagoma scura con silhouette bruciata | Il detector lavora su forma/contorno (buono in silhouette), mentre `OSNet` riduce automaticamente il peso se la varianza luminanza sul crop supera la soglia di *clipping* (`> 35%` pixel saturi). |
| **Dinamica Fisica** | **Corsa laterale rapida + Motion Blur** | Colpi a vuoto nonostante la mira corretta | Compensazione ego-motion + predizione Kalman rigida (max `48 px` / `0,35 × w_bbox`) protetta dal **Depth Cover Guard** (nessun colpo dietro il divano). |
| **Occlusione** | **Giocatore sporge solo 15% (testa/spalla da divano)** | Pose estimation fallisce o allucina il torso sul divano | **Mask-Gated Keypoint Filter** scarta tutte le giunture fuori dalla maschera raffinata; fallback euristico testa sul 22% superiore della maschera esposta. |
| **Occlusione** | **Due amici si incrociano / si sovrappongono** | ID Swap del tracker o colpo assegnato al giocatore dietro | Risoluzione Z tramite mediana profondità erosa (`Depth Anything` / WebXR Depth) + ri-assegnazione post-incrocio tramite `OSNet-x0.25` e `Z-MIF` Hungarian Solver. |
| **Identità** | **Abiti identici / Cold-Start (0–2 s)** | Ambiguità tra 2 giocatori fermi vestiti uguali | **Retroactive Track-Lock Buffer (`1,5 s`):** risolve il colpo al primo micro-movimento/sparo; in 1v1 assegna immediatamente all'unico avversario se `phoneUp == true`. |
| **Identità** | **Passanti estranei (familiari in casa / persone al parco)** | Sparare a uno sconosciuto danneggia un amico | **Classe Nulla $\varnothing$ (Bystander Classifier):** penalizza chi non tiene lo smartphone alzato (`phoneUp < 0,25`) e chi ha cinematica scorrelata da tutti i peer. |
| **Rete & Browser** | **Router con AP Isolation o permesso Local Network negato** | ICE `host` mDNS fallisce, partita non si avvia | **Dual-Path ICE:** timeout rapido `1,2 s` su candidati locali → failover automatico su server STUN/TURN regionale + micro-guida visiva per abilitare Rete Locale. |
| **Rete & Browser** | **Utente iOS apre link in Chrome/Instagram in-app browser (`WKWebView`)** | WebRTC/WebGPU instabili o `getUserMedia` bloccato | Rilevamento UA/capabilities al boot → schermata elegante *"Apri in Safari per prestazioni massime (1 tap)"* con copia link automatica. |
| **Ciclo di Vita OS** | **Telefonata, notifica o switch app (`visibilitychange`)** | Socket congelato, disconnessione immediata o schermo spento | Stato `PAUSED_RECONNECTING` (`15 s` grace period sul server/host), ri-acquisizione automatica `navigator.wakeLock` e camera track al `visibilityState === 'visible'`. |
| **Permessi** | **Negazione `DeviceMotion`/`DeviceOrientation` su iOS** | Perdita ego-motion e canale IMU `Z-MIF` | Modalità *Degraded Vision-Only*: disabilita ego-motion gyro (usa stima ottica sfondo ridotta), mantiene 1v1 giocabile con banner persistente per ripristinare i sensori. |
| **Offline & Asset** | **Rete lenta al parco durante il caricamento modelli ONNX (~62 MB)** | Abbandono utente all'onboarding | **Service Worker + Cache Storage (PWA):** modelli quantizzati scaricati progressivamente con priority loading (`YOLO26n-seg` 6 MB per primo → gioco avviabile in ~3 s; `Depth` scaricato in background) e salvati persistentemente su dispositivo. |

---

## 2. Architettura del Deterministic Testing & Validation Harness

Per raggiungere una qualità *"senza bug"* non ci si può affidare a test manuali estemporanei in corridoio. Il blueprint prevede un **Harness di Testing Deterministico Offline** costruito fin dalla Fase 1:

### 2.1 Multi-Device Synchronized Trace Recorder (`.arfps-trace`)
Una modalità sviluppatore nella PWA registra sessioni reali multi-dispositivo (es. 2–4 tester in salotto con divani e al parco) salvando un archivio sincronizzato tramite NTP:
- Stream video camera (`720p@60fps` MP4 / WebM).
- Stream sensori grezzi `DeviceMotion` + `DeviceOrientation` @ `60 Hz` (binario).
- Log completo dei pacchetti WebRTC ricevuti dai peer remoti.
- Annotazioni *Ground Truth* (chi era visibile, quali frame erano occlusi dal divano, ID reale di ogni persona, timestamp esatti degli spari).

### 2.2 Pipeline di Regressione CI & KPI Gate Bloccanti
Ogni modifica agli shader WGSL, ai pesi `Z-MIF`, al modello ONNX o al protocollo WebRTC viene rieseguita in modo deterministico sul dataset di tracce registrate prima di qualsiasi rilascio:

| KPI di Qualità | Metodo di Misura (Offline Replay / Device Lab) | Soglia Gate Bloccante (Release) |
| :--- | :--- | :---: |
| **Accuratezza Copertura ("Sofa False-Hit Rate")** | % di spari mirati su mobili/divani entro `10 px` dal bordo della sagoma che generano un falso hit | **$\le 1{,}5\%$** |
| **Qualità Maschera (`mIoU` su bordo copertura)** | Confronto maschera `YOLO26n-seg + Bilateral` vs Ground Truth (`EdgeTAM`/manuale) | **$\ge 0{,}88$** |
| **Recall Colpi in Corsa (`v > 3,5 m/s`)** | % di spari sul bersaglio in sprint laterale correttamente registrati | **$\ge 92{,}0\%$** |
| **Accuratezza `Z-MIF` (1v1 con/senza passanti)** | Precisione assegnazione `victimId` su tracce 1v1 reali | **$\ge 97{,}0\%$** |
| **Accuratezza `Z-MIF` (4 giocatori attivi, dopo 4 s)** | Precisione assegnazione `victimId` in schermaglia 4 giocatori | **$\ge 90{,}0\%$** |
| **Rifiuto Passanti (*Bystander Rejection Rate*)** | % di passanti estranei classificati correttamente come $\varnothing$ | **$\ge 94{,}0\%$** |
| **Latenza Shot-to-Victim E2E (LAN, P95)** | Differenza timestamp tap tiratore → evento feedback su vittima | **$\le 80\text{ ms}$** |
| **Picco VRAM su iOS Safari** | Profiling Safari Web Inspector / Memory Instrumentation | **$\le 240\text{ MB}$** |
| **Stabilità Termica Sessione Lunga** | Test continuo 25 min su iPhone 14 + Android mid-high (`Governor` attivo) | **0 crash/reload WebKit, FPS $\ge 30$** |

---

## 3. Roadmap Commerciale a 4 Fasi (Da Zero al Mercato)

```mermaid
flowchart LR
    P1["Fase 1: PoC CV & Occlusione (Settimane 1-4)"] --> G1{"Gate 1: Sofa False-Hit <= 2% & 60 FPS Render"}
    G1 --> P2["Fase 2: Vertical Slice 1v1 WebRTC (Settimane 5-9)"]
    P2 --> G2{"Gate 2: E2E <= 80 ms LAN & 1v1 ID >= 97%"}
    G2 --> P3["Fase 3: Beta Arena N-Giocatori & Z-MIF (Settimane 10-16)"]
    P3 --> G3{"Gate 3: 4-6 Player ID >= 90% & 25m Thermal OK"}
    G3 --> P4["Fase 4: Polish Commerciale, Capacitor & Lancio (Settimane 17-24)"]
```

### Dettaglio delle Fasi e Criteri Go/No-Go

| Fase | Durata Stimata | Deliverable Tecnici Chiave | Criterio Go/No-Go |
| :--- | :---: | :--- | :--- |
| **Fase 1 — Proof of Concept (Single Device)** | 4 settimane | Bootstrap Zero-Copy `Three.js WebGPURenderer` + `ORT WebGPU` su `GPUDevice` condiviso; `YOLO26n-seg` + WGSL Bilateral Edge Tightening + `YOLO26n-pose` ROI; Depth Anything V2 @ 5 Hz; fucile 3D + mani vuote con sway IMU; Trace Recorder. | Rendering `60 FPS`, CV $\ge 20\text{ Hz}$ su iPhone 14 & Android mid-high, **zero colpi attraverso divani** (`False-Hit <= 2%`), VRAM `< 240 MB`. |
| **Fase 2 — Vertical Slice Giocabile (1v1 PvP)** | 5 settimane | Server signaling QR/Codice 4 caratteri; Dual-Channel Binary WebRTC (`44 B`/`48 B`) + Dual-Path ICE; Lag-Compensation Rewind Buffer; filtro `phoneUp` + Bystander $\varnothing$; feedback sub-bass WebAudio + danni testa/torso/arti; modalità *Duello 1v1*. | Playtest reale in salotto/parco con amici: latenza P95 LAN $\le 80\text{ ms}$, onboarding `< 10 s`, accuratezza ID 1v1 $\ge 97\%$. |
| **Fase 3 — Beta Multiplayer (3–8 Giocatori)** | 7 settimane | Motore completo `Z-MIF` (Correlazione NCC 3 canali + Mutual LoS + Online Compass Bias + `OSNet-x0.25` condiviso a 64 B + Hungarian + Retroactive Lock); Topologia Star-Host / Edge SFU; Anti-Cheat Peer-Quorum; Adaptive Thermal Governor; modalità *Tutti contro Tutti* e *Squadre 2v2 / 3v3*. | Accuratezza ID 4–6 giocatori $\ge 90\%$ dopo 4 s; 0 reload WebKit in sessione continua da 25 min; playtest beta chiusa con 50+ utenti reali. |
| **Fase 4 — Prodotto Commerciale & Scaling** | 8 settimane | Polish AAA (arsenale 5+ armi, oggetti tattici, relighting TSL real-time, audio spaziale, progressione/classifiche); Service Worker PWA caching intelligente; **opzionale Capacitor Native Wrapper** per App Store/Play Store; telemetria crash/latenza anonima; lancio pubblico. | KPI gate CI al 100%, Retention D7 beta $\ge 25\%$, onboarding virale QR con tasso di completamento match $> 80\%$. |

---

## 4. Strategia Ibrida PWA → App Store (Percorso Capacitor)

Scegliere **WebAR / PWA** come motore primario offre un vantaggio commerciale enorme rispetto a un'app nativa tradizionale: **acquisizione virale a frizione zero**. Se 1 giocatore vuole sfidare 4 amici in salotto, gli altri 4 non devono scaricare 400 MB dall'App Store: inquadrano un QR code e giocano in 10 secondi.

Tuttavia, per massimizzare il successo commerciale su larga scala, il blueprint prevede un **upgrade pulito a *thin native shell* (Capacitor / Swift + Kotlin plugin)** mantenendo **~95% della stessa codebase TypeScript + WebGPU**, da attivare solo quando si verificano questi **trigger decisionali**:

| Trigger Commerciale / Tecnico | Cosa Sblocca il Thin Wrapper Capacitor | Impatto sul Gioco |
| :--- | :--- | :--- |
| **Feedback tattile AAA su iPhone** | Bridge nativo **Apple CoreHaptics** | Rinculo arma e colpi subiti ultra-realistici anche su iOS (aggirando il blocco Safari di `navigator.vibrate`). |
| **Cold-Start 100% istantaneo in tornei 6–12 giocatori** | Bridge **Apple `NearbyInteraction` (UWB)** & Android UWB API | Ranging centimetro + direzione azimutale in `0,1 s` anche con giocatori immobili vestiti identici (fuso come 5° canale opzionale in `Z-MIF`). |
| **Precisione copertura millimetrica su iPhone Pro** | Bridge **ARKit `SceneDepth` (LiDAR)** | Sostituisce `Depth Anything` risparmiando `72 MB` di VRAM e ~5% GPU sui modelli Pro. |
| **Visibilità organica & Pagamenti In-App** | Distribuzione **App Store / Google Play** + IAP nativi | Scoperta organica sugli store pur preservando il **cross-play totale** tra utenti App nativa e amici invitati al volo via browser PWA! |

---

## 5. Strategia di Prodotto, Sicurezza Fisica & Monetizzazione

### 5.1 Fattori Differenzianti per il Successo Commerciale
1. **Onboarding "Instant Living-Room Duel" (`< 10 secondi`):**
   - 1 tap *"Crea Partita"* → genera QR Code a schermo intero → l'amico inquadra con la fotocamera nativa → singolo tap *"Consenti Camera & Sensori & Gioca"* → la partita parte subito, zero registrazione obbligatoria per gli ospiti.
2. **Modalità di Gioco Progettate per Ambienti Reali:**
   - *Casa / Interno (2–4 giocatori):* **Duello Tattico** (danno elevato, coperture dietro divani/porte, ricarica con gesto fisico di abbassare il telefono verso il basso rilevato dall'IMU!).
   - *Parco / Giardino (4–12 giocatori):* **Battle Royale / Cattura la Zona** (aree sicure dinamiche, scudi temporanei, oggetti virtuali lanciabili).
   - *Allenamento Solo (Single Player):* **Target Range AR** (bersagli 3D che sfruttano la depth map della stanza per spuntare da dietro il tuo divano reale — garantisce divertimento anche quando gli amici non sono presenti!).
3. **Sicurezza Fisica Obbligatoria (Responsabilità Commerciale):**
   - Disclaimer iniziale rapido + rilevamento ostacoli ravvicinati dalla Depth Map: se il giocatore corre all'indietro o verso un muro/mobile a `< 0,6 m`, un avviso periferico rosso sul bordo dello schermo segnala l'ostacolo per prevenire urti.

### 5.2 Modello di Monetizzazione Etico (Zero Pay-to-Win)
- **Modello Base:** **Free-to-Play** per massimizzare l'effetto rete (chiunque può unirsi gratis a una partita di un amico via link/QR).
- **Ricavi Sostenibili:**
  1. **Cosmetica AR Premium:** skin armi 3D (sci-fi, tattiche, laser retro, guanti/mani stilizzati), traccianti colorati, effetti particellari di eliminazione visibili in AR.
  2. **Arena Pass / Modalità Avanzate:** modalità personalizzate (es. Infetto, Cecchino 1-hit, tornei fino a 12 giocatori con server Edge SFU dedicato e statistiche/replay).
  3. **B2B / Eventi & Feste (Licenza Venue):** pacchetti per feste di compleanno, team building aziendali e parchi divertimento (senza alcun costo hardware di fucili laser tag fisici!).

---
*Torna all'indice esecutivo in [README.md](./README.md).*
