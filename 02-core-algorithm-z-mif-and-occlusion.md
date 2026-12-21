# 02 — Specifica Matematica & Algoritmo Core: Occlusioni Fisiche & Identificazione `Z-MIF`

> **Documento precedente:** [01-sota-research-and-benchmarks.md](./01-sota-research-and-benchmarks.md)  
> **Documento successivo:** [03-system-architecture-and-webrtc.md](./03-system-architecture-and-webrtc.md)  
> **Obiettivo:** Definire in modo matematicamente rigoroso e implementabile i due motori core del gioco:
> 1. **Mask-Gated Hybrid Occlusion & Hitbox Engine** (risoluzione rigorosa di coperture dietro mobili, hitbox anatomiche e corsa veloce).
> 2. **`Z-MIF` (*Zero-Calibration Multi-Modal Bayesian Identity Fusion*)** (identificazione istantanea dei giocatori reali senza alcuna calibrazione preventiva, con filtraggio dei passanti).

---

## 1. Spazi di Coordinate, Disaccoppiamento 60 Hz / 20 Hz e Compensazione Ego-Motion

Per mantenere **60 FPS fluidi di rendering** pur eseguendo l'inferenza CV principale a **20–30 Hz** (mantenendo il duty cycle GPU al `~62,7%` senza throttling termico), il motore separa il ciclo di **Inferenza CV ($t_{\text{cv}}$)** dal ciclo di **Rendering & Input ($t_{\text{ren}}$)** tramite una **riproiezione omografica giroscopica a 60 Hz**.

### 1.1 Modello Camera & Omografia Giroscopica
Sia $\mathbf{K}$ la matrice intrinseca approssimata della fotocamera (stimata dal FoV orizzontale/verticale del sensore o dal rapporto d'aspetto `1280×720` con focale nominale $f_x \approx f_y \approx 0{,}85 \cdot W$):

$$\mathbf{K} = \begin{bmatrix} f_x & 0 & c_x \\ 0 & f_y & c_y \\ 0 & 0 & 1 \end{bmatrix}$$

Tra l'ultimo frame CV valido $t_{\text{cv}}$ e il frame di render/sparo corrente $t_{\text{ren}}$ ($\Delta t \le 50\text{ ms}$), il giroscopio (`DeviceMotionEvent.rotationRate` @ 60 Hz) misura la rotazione relativa incrementale della fotocamera $\mathbf{R}_{\Delta t} \in SO(3)$. Ogni pixel $(u, v)$ della maschera di segmentazione, dei keypoint e della depth map viene riproiettato a 60 Hz senza latenza percepita tramite l'omografia rotazionale:

$$\tilde{\mathbf{x}}' = \mathbf{H}_{\Delta t} \tilde{\mathbf{x}}, \qquad \mathbf{H}_{\Delta t} = \mathbf{K} \, \mathbf{R}_{\Delta t} \, \mathbf{K}^{-1}$$

### 1.2 Isolamento del Moto Reale del Bersaglio (Ego-Motion Subtraction)
Quando il tiratore ruota lo smartphone a sinistra per inseguire un amico, l'intera scena trasla a destra sullo schermo. Per correlare il moto visivo del bersaglio $k$ con il suo IMU reale, sottraiamo esattamente il flusso rotazionale del tiratore dalla velocità apparente del centroide $\mathbf{c}_k = (u_k, v_k)$:

$$\mathbf{v}_k^{\text{ego}} = \frac{\pi(\mathbf{H}_{\Delta t} \, [u_k, v_k, 1]^T) - [u_k, v_k]^T}{\Delta t}$$

$$\mathbf{v}_k^{\text{true}} = \mathbf{v}_k^{\text{raw}} - \mathbf{v}_k^{\text{ego}}$$

dove $\pi([x, y, w]^T) = [x/w, y/w]^T$. In questo modo una rotazione brusca della mano del tiratore produce $\mathbf{v}_k^{\text{true}} \approx \mathbf{0}$ per un bersaglio fermo, evitando falsi segnali nella correlazione cinematica `Z-MIF`.

---

## 2. Motore di Occlusione Fisica e Hitbox Anatomiche ("Il Problema del Divano")

L'obiettivo è garantire la fisica intuitiva del mondo reale: **se un giocatore è nascosto dietro un divano, la sua sagoma non è esposta e nessun colpo passa; se sporge testa o spalla, solo i pixel realmente visibili sono colpibili**.

```mermaid
flowchart TD
    IN["Camera External Texture (720p)"] --> SEG["YOLO26n-seg FP16 (384x384, NMS-Free)"]
    SEG --> PROTO["WGSL Prototype Assembly (32 Protos -> Mask M_raw)"]
    IN --> BILAT["WGSL Joint Bilateral Edge Tightening (RGB-Guided)"]
    PROTO --> BILAT
    BILAT --> MTIGHT["Refined Instance Mask M_k(u,v) + Eroded Core"]
    MTIGHT --> ROI["ROI Crop Target nel Cono di Mira"]
    ROI --> POSE["YOLO26n-pose FP16 (256x192, 17 Keypoints)"]
    POSE --> GATE["Mask-Gated Keypoint Filter (Reject Occluded Joints)"]
    MTIGHT --> GATE
    IN --> DEP["Async Depth Anything V2 Small (5 Hz + Gyro Warp)"]
    GATE --> HIT["Reticle Hit-Test & Multi-Player Z-Order Resolver"]
    MTIGHT --> HIT
    DEP --> HIT
```

### 2.1 Stage A — Assemblaggio Maschera & *Joint Bilateral Edge Tightening* (WGSL)
`YOLO26n-seg` produce, senza NMS, fino a $M_{\max} = 10$ istanze `person` con vettore di 32 coefficienti $\mathbf{w}_k \in \mathbb{R}^{32}$ e un tensore di 32 maschere prototipo $\mathbf{P} \in \mathbb{R}^{32 \times 96 \times 96}$. La maschera grezza upscalata alla risoluzione di lavoro (`384×216` in 16:9) è:

$$M_k^{\text{raw}}(u, v) = \sigma\!\left(\sum_{c=1}^{32} w_{k,c} \, P_c(u, v)\right)$$

Poiché la risoluzione nativa `96×96` può generare un leggero *bleeding* di 4–8 pixel sopra il bordo del divano, un compute shader WGSL (`0,5 ms`) esegue un **Joint Bilateral Guided Refinement** ancorato alla luminanza/crominanza RGB reale $I(u, v)$ del frame camera:

$$M_k^{\text{tight}}(\mathbf{p}) = \frac{1}{Z(\mathbf{p})} \sum_{\mathbf{q} \in \mathcal{N}_r(\mathbf{p})} M_k^{\text{raw}}(\mathbf{q}) \cdot \exp\!\left(-\frac{\|\mathbf{p} - \mathbf{q}\|^2}{2\sigma_s^2}\right) \cdot \exp\!\left(-\frac{\|I(\mathbf{p}) - I(\mathbf{q})\|^2}{2\sigma_r^2}\right)$$

con raggio $r = 3$, $\sigma_s = 2{,}0\text{ px}$, $\sigma_r = 0{,}08$ (in spazio RGB normalizzato).  
**Effetto fisico:** il bordo della maschera "scatta" esattamente lungo il gradiente visivo netto tra il tessuto del divano e la maglietta/testa del giocatore. Applichiamo infine una **micro-erosione di sicurezza** di 2 pixel lungo i bordi di occlusione per eliminare colpi "di striscio" attraverso gli spigoli.

### 2.2 Stage B — *Mask-Gated Anatomical Hitboxes* (Zero Colpi Attraverso Coperture)
I modelli di pose estimation sono addestrati a **predire anche giunture occluse** (es. stimano dove si trova l'anca o il petto dietro un divano basandosi sulla posizione della testa). Per impedire che una giuntura allucinata dietro il divano diventi colpibile, imponiamo la regola rigorosa di **Mask-Gating**:

Un keypoint anatomico $j \in \{0,\dots,16\}$ dell'istanza $k$ a coordinate $(u_j, v_j)$ con confidenza $c_j$ è **attivo e colpibile** se e solo se:

$$\text{Valid}(k, j) \iff \left(c_j \ge \tau_{\text{kp}}\right) \;\land\; \left(M_k^{\text{tight}}(u_j, v_j) \ge \tau_{\text{mask}}\right)$$

con $\tau_{\text{kp}} = 0{,}40$ e $\tau_{\text{mask}} = 0{,}62$.

Quando il tiratore preme **SPARA** con mirino a coordinate $\mathbf{r} = (u_r, v_r)$ (incluse eventuale dispersione balistica $\Delta \mathbf{r}_{\text{spread}}$ dell'arma):
1. **Test primario di copertura (Pixel-Mask Gate):** campioniamo una rosa compatta di 5 punti (centro $\mathbf{r}$ + 4 offset a $\pm 3\text{ px}$). Il colpo può registrare un hit sull'istanza $k$ **solo se** almeno 3 punti su 5 soddisfano $M_k^{\text{tight}} \ge \tau_{\text{mask}}$. Se il mirino è sul divano, $M_k^{\text{tight}} \approx 0$ → **MISS garantito al 100%**.
2. **Classificazione della Zona di Danno Anatomica:**
   - **Testa (`2,0×` danno):** distanza del mirino $\mathbf{r}$ dal centroide dei keypoint testa validi `{nose, l_eye, r_eye, l_ear, r_ear}` inferiore al raggio cranico dinamico $R_{\text{head}} = 0{,}65 \cdot \max(\text{ear\_dist}, 0{,}28 \cdot \text{shoulder\_dist})$, **oppure** (se il giocatore sporge solo con la sommità del capo e i keypoint facciali falliscono) pixel nel 22% superiore di una maschera piccola con aspect ratio cranico.
   - **Torso (`1,0×` danno):** punto $\mathbf{r}$ interno al poligono convesso formato dai keypoint validi `{l_shoulder, r_shoulder, l_hip, r_hip}` (o estrapolato superiormente se le anche sono coperte dal divano ma spalle + maschera torso sono visibili).
   - **Arti (`0,6×` danno):** qualunque altro pixel valido appartenente a $M_k^{\text{tight}}$ (braccia, mani, gambe, piedi che sporgono da dietro un angolo).

### 2.3 Stage C — Ordinamento Z Multi-Giocatore (Sovrapposizione & Copertura Ambientale)
Se al punto di mira $\mathbf{r}$ più istanze $k_1, k_2$ hanno maschera valida (es. Marco corre davanti a Luca), oppure se vogliamo verificare che nessun oggetto di primo piano non segmentato si frapponga:
1. Per ciascuna istanza candidata $k$, calcoliamo la **profondità mediana robusta** sulla regione interna erosa della maschera (escludendo i bordi per evitare outlier di profondità):
   $$z_k = \operatorname{median}_{(u, v) \in \operatorname{erode}(M_k^{\text{tight}})} D_{\text{warp}}(u, v)$$
   dove $D_{\text{warp}}$ è la mappa di profondità metrica (Android WebXR Depth) o relativa invertita (`Depth Anything V2 Small` @ 5 Hz riproiettata tramite $\mathbf{H}_{\Delta t}$).
2. **Risoluzione del bersaglio colpito:** vince univocamente l'istanza più vicina alla fotocamera:
   $$k^* = \arg\min_{k:\, M_k^{\text{tight}}(\mathbf{r}) \ge \tau_{\text{mask}}} z_k$$
3. **Stima metrica della distanza (senza LiDAR):** su dispositivi senza Depth metrica, convertiamo la profondità relativa in distanza stimata $\hat{d}_k$ (in metri) fondendo l'ampiezza spalle/altezza maschera calibrata antropometricamente:
   $$\hat{d}_k = \operatorname{clamp}\!\left(\frac{f_y \cdot H_{\text{ref}}}{h_{\text{vis},k} / \rho_{\text{vis},k}},\; 0{,}8\text{ m},\; 35{,}0\text{ m}\right)$$
   dove $H_{\text{ref}} = 1{,}72\text{ m}$ (o $W_{\text{shoulders}} = 0{,}42\text{ m}$ quando la parte inferiore è coperta dal divano!) e $\rho_{\text{vis},k} \in (0, 1]$ è la frazione verticale visibile stimata dai keypoint presenti.

### 2.4 Stage D — Compensazione Motion Blur & Corsa Rapida
Quando un giocatore corre lateralmente a $5\text{ m/s}$ a $4\text{ m}$ di distanza, si sposta di circa $45\text{–}65\text{ px}$ tra un tick CV a 20 Hz (`50 ms`) e il successivo. Per evitare colpi "a vuoto" frustranti durante la corsa:
- Il tracker ByteTrack mantiene per ogni istanza un **Filtro di Kalman a velocità costante** nello spazio compensato dall'ego-motion: $\hat{\mathbf{c}}_k(t_{\text{ren}}) = \mathbf{c}_k(t_{\text{cv}}) + \mathbf{v}_k^{\text{true}} \cdot \Delta t$.
- Al momento dello sparo, trasliamo la maschera $M_k^{\text{tight}}$ sia per la rotazione del tiratore ($\mathbf{H}_{\Delta t}$) sia per lo spostamento rigido predetto $\Delta \mathbf{u}_k = \mathbf{v}_k^{\text{true}} \cdot \Delta t$, **limitando rigorosamente il shift massimo a $\min(0{,}35 \cdot w_{\text{bbox}}, 48\text{ px})$** e verificando che la depth map locale al punto predetto non indichi un ostacolo statico più vicino del giocatore ($D(\mathbf{r}) \ge z_k - \epsilon_{\text{cover}}$). In questo modo i giocatori in corsa sono fluidi da colpire, ma non è possibile "piegare i proiettili" dietro il divano.

---

## 3. Algoritmo Core `Z-MIF`: Identificazione Istantanea Senza Calibrazione

Il problema più difficile dell'intero progetto: al secondo $t = 0$, il telefono del Giocatore $A$ vede $K$ sagome umane sullo schermo, mentre sulla rete WebRTC ci sono $N - 1$ amici connessi. **Nessuno ha scattato foto di calibrazione, nessuno indossa QR code, e potrebbero esserci passanti estranei.**

`Z-MIF` (*Zero-Calibration Multi-Modal Bayesian Identity Fusion*) risolve l'assegnazione:

$$\phi_t : \mathcal{T}_t = \{k_1, \dots, k_K\} \longrightarrow \mathcal{P} \cup \{\varnothing\} = \{p_1, \dots, p_{N-1}, \varnothing\}$$

dove $\varnothing$ rappresenta esplicitamente la **Classe Nulla (Passante non giocatore)**.

### 3.1 Aggiornamento Bayesiano Ricorsivo con Decadimento Controllato
Per ogni coppia $(k, p)$ manteniamo la log-probabilità non normalizzata $L_t(k, p)$ aggiornata a 20 Hz:

$$L_t(k, p) = \operatorname{clamp}\!\left(\gamma \cdot L_{t-1}(k, p) + \Delta \mathcal{L}_t(k, p),\; -L_{\max},\; +L_{\max}\right)$$

dove:
- $\gamma = 0{,}975$ (decadimento esponenziale per tick a 20 Hz, emivita $\approx 1{,}4\text{ s}$: permette di correggere rapidamente eventuali errori di associazione se due giocatori si incrociano).
- $L_{\max} = 12{,}0$ (impedisce saturazione irreversibile).
- L'evidenza istantanea fonde **4 canali ortogonali** con pesi adattivi:

$$\Delta \mathcal{L}_t(k, p) = w_{\text{kin}} \, S_{\text{kin}}(k, p) + w_{\text{los}} \, S_{\text{los}}(k, p) + w_{\text{act}} \, S_{\text{act}}(k, p) + w_{\text{reid}} \, S_{\text{reid}}(k, p)$$

La probabilità a posteriori per ciascuna traccia $k$ si ottiene via softmax includendo la classe passante $\varnothing$:

$$P_t(p \mid k) = \frac{\exp(L_t(k, p))}{\exp(L_t(k, \varnothing)) + \sum_{q \in \mathcal{P}} \exp(L_t(k, q))}$$

---

### 3.2 I 4 Segnali Indipendenti + Filtro Passanti

#### Canale 1 — Correlazione Cinematica Visivo-Inerziale $S_{\text{kin}}(k, p)$ (Ancora Zero-Calibration Primaria)
Ogni smartphone trasmette a **20 Hz** via WebRTC (`PKT_KINEMATIC_TELEMETRY`, 44 byte) una firma cinematica compatta completamente **invariante rispetto a vestiti, luce e deriva della bussola**:
- $a_z^{(p)}(t)$: accelerazione verticale lineare (gravità rimossa via filtro complementare IMU) → cattura istantaneamente **accovacciarsi dietro il divano, rialzarsi per sporgersi, saltare, cadenza del passo**.
- $e_h^{(p)}(t)$: inviluppo RMS dell'accelerazione orizzontale + frequenza del passo $f_{\text{step}}^{(p)}(t)$ → cattura **partenze, frenate brusche, scatti**.
- $\omega_{\text{yaw}}^{(p)}(t)$: velocità angolare di imbardata dal giroscopio → **priva di drift magnetico**; cattura il momento esatto in cui il giocatore si gira.

Sul dispositivo del tiratore $A$, per ogni traccia visiva $k$ estraiamo sullo stesso buffer scorrevole di $W = 2{,}5\text{ s}$ ($50$ campioni @ 20 Hz) i corrispettivi visivi (compensati dall'ego-motion):
- $\ddot{y}_k^{\text{vis}}(t)$: accelerazione verticale normalizzata del capo/spalle (divisa per l'altezza stimata della sagoma per renderla invariante alla distanza!).
- $e_k^{\text{vis}}(t) = \|\mathbf{v}_k^{\text{true}}(t)\| / h_{\text{vis},k}$: profilo di velocità/stop-start normalizzato.
- $\dot{\theta}_k^{\text{vis}}(t)$: derivata dell'angolo di orientamento delle spalle dai keypoint `YOLO26n-pose`.

Calcoliamo la **Normalized Cross-Correlation (NCC) tollerante al lag** $\delta \in \{-3, \dots, +3\}$ campioni ($\pm 150\text{ ms}$ per assorbire jitter di rete):

$$\rho_m(k, p) = \max_{\delta \in [-3, 3]} \frac{\sum_{\tau=1}^{W} \tilde{x}_{k,m}(\tau) \, \tilde{u}_{p,m}(\tau + \delta)}{\sqrt{\sum \tilde{x}_{k,m}^2} \sqrt{\sum \tilde{u}_{p,m}^2} + \varepsilon}$$

per ciascuno dei 3 canali $m \in \{\text{vert}, \text{horiz}, \text{yaw}\}$, applicando un **variance gate** $g_m = \sigma(\frac{\text{std}(x_{k,m}) - \tau_{\text{var}}}{s_m})$ (se il giocatore è fermo, la varianza è bassa e $g_m \to 0$, evitando correlazioni spurie su rumore):

$$S_{\text{kin}}(k, p) = \frac{\sum_m \alpha_m \, g_m \, \rho_m(k, p)}{\sum_m \alpha_m \, g_m + \varepsilon}, \qquad (\alpha_{\text{vert}} = 0{,}45,\; \alpha_{\text{horiz}} = 0{,}35,\; \alpha_{\text{yaw}} = 0{,}20)$$

> **Perché $\alpha_{\text{vert}} = 0{,}45$ è così potente?** In un gioco con coperture reali (divani, muretti, sporgersi, correre), il profilo verticale (abbassarsi/alzarsi + rimbalzo del passo) è **identico da qualunque angolazione della camera** (frontale, laterale o di schiena) e non risente di alcun errore di bussola!

#### Canale 2 — Geometria di Linea di Vista Reciproca & Stima Online del Bias Bussola $S_{\text{los}}(k, p)$
Indoor, i magnetometri degli smartphone possono soffrire di offset statici locali di $20^\circ\text{–}60^\circ$ dovuti a cemento armato e mobili metallici. Invece di fidarci della bussola grezza, stimiamo online il bias relativo $b_{A,p}$ tra il telefono $A$ e il telefono $p$:
- Il rilevamento della traccia $k$ indica l'angolo orizzontale rispetto all'asse ottico $\beta_k = \arctan\!\left(\frac{u_k - c_x}{f_x}\right)$, quindi il rilevamento assoluto stimato da $A$ verso $k$ è $\psi_{A \to k} = \psi_A + \beta_k$.
- Se la pose estimation di $k$ mostra che la persona è rivolta verso $A$ (`facingScore` $> 0{,}7$) e il peer $p$ trasmette simultaneamente `seeingTarget == true` con heading $\psi_p$, in un'osservazione reciproca vale la relazione geometrica:
  $$\Delta \psi_{\text{err}}(k, p) = \operatorname{wrap}_{[-\pi, \pi]}\!\left(\psi_p - (\psi_{A \to k} + \pi) - \hat{b}_{A,p}\right)$$
- Quando $P_t(p \mid k) > 0{,}80$, aggiorniamo l'offset magnetico $\hat{b}_{A,p}$ con media esponenziale circolare ($\eta = 0{,}05$). Lo score geometrico è:
  $$S_{\text{los}}(k, p) = \mathbb{I}[\text{mutual}(k, p)] \cdot \cos\!\big(\Delta \psi_{\text{err}}(k, p)\big) \cdot \exp\!\left(-\frac{|\hat{d}_k - \hat{d}_p|^2}{2 \sigma_d^2}\right)$$
  dove $\hat{d}_p$ è la distanza del bersaglio osservato dal peer $p$ ($\sigma_d = 2{,}5\text{ m}$). In uno scontro frontale (duello), questo singolo segnale riduce istantaneamente i candidati con altissima precisione.

#### Canale 3 — Sincronizzazione Micro-Eventi di Azione $S_{\text{act}}(k, p)$
Ogni volta che il peer $p$ preme **SPARA** (o cambia arma/si accovaccia), invia `PKT_SHOT_EVENT` con timestamp sincronizzato $t_s$. Se entro $\pm 80\text{ ms}$ la traccia $k$ soddisfa:
- Postura `phoneUp` (polsi sollevati davanti al torso/viso rilevati da `YOLO26n-pose`),
- Direzione busto compatibile con l'angolo di mira del peer $p$,
- Eventuale micro-impulso visivo di rinculo/movimento polsi,

allora $S_{\text{act}}(k, p)$ fornisce un boost impulsivo positivo ($+1{,}8$ log-odds), mentre i peer che *non* hanno sparato in quella finestra non ricevono penalità eccessive.

#### Canale 4 — Auto-Bootstrapping Visual Re-ID Online $S_{\text{reid}}(k, p)$
Qui la pipeline diventa **sempre più precisa dopo i primi 2–4 secondi di gioco**, senza alcuna calibrazione manuale:
1. **Estrazione Mascherata (Zero Background Leakage):** quando una traccia $k$ è ben visibile ($\text{maskCoverage} > 0{,}55$), un compute shader WGSL ritaglia il bounding box (`256×128`), sostituisce tutti i pixel con $M_k^{\text{tight}} < 0{,}5$ con il colore medio neutro ImageNet (`[0.485, 0.456, 0.406]`) e passa il tensore a **`OSNet-x0.25` (FP16 WebGPU)** ottenendo un embedding L2-normalizzato $\mathbf{e}_k \in \mathbb{R}^{512}$ + un descrittore colorimetrico CIE-Lab a 2 fasce (torso superiore / parte inferiore, 6 byte).
2. **Harvest & Condivisione Peer-to-Peer:** non appena $P_t(p \mid k) > 0{,}85$ e il margine sul secondo candidato supera $0{,}25$, il dispositivo $A$ inserisce $\mathbf{e}_k$ nella galleria online $\mathcal{G}_p$ (prototipo EMA + max 5 viste angolari diverse) e trasmette agli amici una proiezione compressa a **64 byte int8** (`PKT_REID_SIGNATURE`, matrice di proiezione ortogonale fissa seed-deterministica condivisa da tutti i client).
3. **Effetto Rete (Consenso Cross-Camera):** basta che *uno qualsiasi* dei giocatori ottenga un lock cinematico su Marco nei primi 3 secondi perché **tutti i dispositivi della partita** riconoscano Marco istantaneamente a vista — anche se resta immobile o sporge per 0,3 s da dietro un divano!
4. **Score Re-ID:**
   $$S_{\text{reid}}(k, p) = \begin{cases} 0 & \text{se } \mathcal{G}_p = \emptyset \\ \alpha_{\text{os}} \max_{\mathbf{g} \in \mathcal{G}_p} (\mathbf{e}_k \cdot \mathbf{g}) + (1 - \alpha_{\text{os}}) \, S_{\text{Lab}}(k, p) - \tau_{\text{sim}} & \text{altrimenti} \end{cases}$$
   con $\alpha_{\text{os}} = 0{,}80$ e soglia di neutralità $\tau_{\text{sim}} = 0{,}52$.

#### Classe Nulla — Classificatore Passanti $L_t(k, \varnothing)$
Per evitare di colpire persone estranee alla partita (es. familiari in casa o passanti al parco), la classe $\varnothing$ accumula evidenza positiva quando:
- **Assenza postura telefono (`phoneUp == false`):** polsi costantemente abbassati lungo i fianchi o schiena rivolta senza impugnare smartphone ($+0{,}45$/tick fino al clamp).
- **Incoerenza cinematica globale:** la traccia $k$ si muove chiaramente ($\text{std}(x_k) > \tau_{\text{var}}$), ma $\max_{p \in \mathcal{P}} S_{\text{kin}}(k, p) < 0{,}15$ (nessun telefono in partita si sta muovendo in quel modo!).
- **Regola di esclusione 1v1 sicura:** anche in partita 1v1, un passante non viene mai colpito come se fosse l'avversario se $P_t(\varnothing \mid k) > 0{,}60$.

---

### 3.3 Assegnazione Globale Bipartita (Hungarian Algorithm)
A ogni tick CV (20 Hz), i log-odds non vengono usati in modo indipendente per ogni traccia (altrimenti due amici vicini potrebbero essere entrambi assegnati a "Marco"). Costruiamo la matrice di costo $(K \times (N - 1 + K))$ — includendo $K$ colonne dummy per la classe passante $\varnothing$ — con costi $C_{k,p} = -\log P_t(p \mid k)$ e risolviamo il **Linear Sum Assignment (Algoritmo Ungherese)** in complessità $O((K + N)^3)$. Per $K \le 10$ e $N \le 12$, la risoluzione impiega **`< 0,15 ms`** su CPU JS.

---

### 3.4 Protocollo Onesto di Gestione del Cold-Start (*Retroactive Track-Lock*)
Quando un giocatore spara a una traccia $k^*$ nei primissimi secondi del match (o su bersagli fermi e vestiti in modo simile), l'algoritmo applica una macchina a stati deterministica a 3 livelli basata sulla probabilità a posteriori $P^* = P_t(p^* \mid k^*)$ e sul margine $\Delta P = P^* - P_{\text{2nd}}$:

| Regime di Confidenza | Condizione | Azione del Motore | Esperienza Giocatore |
| :--- | :--- | :--- | :--- |
| **1. Lock Certificato (Immediate Hit)** | $P^* \ge 0{,}75$ e $\Delta P \ge 0{,}20$ | Invio immediato `PKT_SHOT_EVENT` con `victimId = p*` → conferma danno `< 55 ms` LAN. | Hit-marker e suono immediati. |
| **2. Ambiguità Cold-Start (Retroactive Track-Lock)** | $0{,}45 \le P^* < 0{,}75$ (o $\Delta P < 0{,}20$) e $P(\varnothing \mid k^*) < 0{,}55$ | Salva l'embedding `OSNet` e i top-2 candidati nel **Pending Shot Buffer** per max **`1,5 s`**. Appena il bersaglio si muove, spara o un altro peer condivide il suo Re-ID, risolve retroattivamente il colpo e assegna il danno! In **modalità 1v1** senza passanti, il colpo è assegnato immediatamente all'unico avversario se `phoneUp == true`. | Feedback immediato di sparo + conferma hit "tattica" appena risolta (`< 1,5 s`), zero falsi colpi a persone sbagliate. |
| **3. Rifiuto Passante / Ambiguità Irrisolta** | $P(\varnothing \mid k^*) \ge 0{,}60$ oppure timeout `1,5 s` senza convergenza | Il colpo viene classificato come `NO_TARGET_PLAYER` (non-giocatore / non confermato). | Indicatore visivo discreto *"Non giocatore"* sul mirino. |

---

## 4. Pseudocodice Dettagliato dell'Algoritmo Core

```typescript
// ============================================================================
// CORE ENGINE PSEUDOCODE: Occlusion Hit-Test + Z-MIF Bayesian Identity Engine
// ============================================================================

interface TrackState {
  trackId: number;
  bbox: [number, number, number, number]; // [x, y, w, h] normalized
  maskSlot: number;                       // index into GPU refined mask atlas
  maskCoverageRatio: number;              // 0..1 fraction of unoccluded body
  keypoints: Keypoint17 | null;           // mask-gated anatomical joints
  medianDepth: number;                    // robust Z from eroded mask
  estDistanceM: number;                   // metric distance estimate
  velTrue: [number, number];              // ego-motion compensated velocity
  phoneUpScore: number;                   // 0..1 smartphone aiming posture
  facingScore: number;                    // 0..1 facing toward shooter camera
  kinBuffer: RingBuffer<VisualKinSample>; // 50 samples @ 20 Hz (2.5s)
  osnetEmbedding: Float32Array | null;    // 512-dim L2-normalized
  labSignature: Uint8Array;               // 6 bytes [L,a,b upper, L,a,b lower]
  logOdds: Map<PeerId | 'NULL', number>;  // Bayesian state
}

// ----------------------------------------------------------------------------
// 1. ZERO-LATENCY SHOT EVALUATION (Executes on Tap @ 60 Hz Render Thread)
// ----------------------------------------------------------------------------
function evaluateShotOnReticle(
  reticleUV: [number, number],
  shotTimestampMs: number,
  tracks: TrackState[],
  gyroDeltaMatrixH: Mat3,
  depthTexWarped: DepthSampler,
  maskAtlasGPU: MaskSampler,
  dtSinceCvMs: number
): ShotEvaluation {
  const candidates: Array<{ track: TrackState; hitZone: HitZone; z: number }> = [];

  for (const track of tracks) {
    // A. Motion-blur & fast-sprint prediction (capped for anti-curve-bullet safety)
    const dtSec = Math.min(dtSinceCvMs / 1000, 0.055);
    const maxShiftPx = Math.min(0.35 * track.bbox[2] * FRAME_W, 48);
    const predShift = clampVec2(scaleVec2(track.velTrue, dtSec), maxShiftPx);

    // B. Inverse-warp reticle into latest CV frame space (gyro + target velocity)
    const cvUV = subVec2(applyHomographyInverse(gyroDeltaMatrixH, reticleUV), predShift);

    // C. 5-point Pixel-Mask Gate (Sofa / Physical Cover Check)
    const maskHits = sample5PointStencil(maskAtlasGPU, track.maskSlot, cvUV, 3 /*px*/);
    if (maskHits < 3) continue; // Occluded by sofa/wall or missed silhouette

    // D. Cover-edge Depth Guard (prevents motion prediction from clipping behind sofa)
    const depthAtReticle = depthTexWarped.sample(reticleUV);
    if (depthAtReticle < track.medianDepth - COVER_DEPTH_EPSILON) {
      continue; // Closer physical object (e.g., sofa armrest) occludes this pixel
    }

    // E. Mask-Gated Anatomical Hitbox Classification
    const hitZone = classifyAnatomicalZone(cvUV, track, maskAtlasGPU);
    candidates.push({ track, hitZone, z: track.medianDepth });
  }

  if (candidates.length === 0) {
    return { hit: false, hitZone: 'MISS', track: null };
  }

  // F. Resolve Multi-Player Overlap via Closest Median Depth Z
  candidates.sort((a, b) => a.z - b.z);
  const winner = candidates[0];

  // G. Resolve Player Identity via Z-MIF Posterior + Cold-Start Policy
  const attribution = resolveIdentityForShot(winner.track, shotTimestampMs);
  return {
    hit: true,
    hitZone: winner.hitZone,
    track: winner.track,
    attribution,
  };
}

// ----------------------------------------------------------------------------
// 2. Z-MIF BAYESIAN UPDATE LOOP (Executes @ 20 Hz in CV/Tracking Worker)
// ----------------------------------------------------------------------------
function updateZMIF(
  tracks: TrackState[],
  peers: Map<PeerId, PeerTelemetryState>,
  selfImu: SelfImuState,
  nowMs: number
): Map<number, AssignmentResult> {
  const GAMMA = 0.975;
  const L_MAX = 12.0;

  for (const track of tracks) {
    // A. Update Null (Bystander) Class Log-Odds
    let maxKinAcrossPeers = -1.0;
    const kinScores = new Map<PeerId, number>();

    for (const [peerId, peer] of peers) {
      const sKin = computeLagTolerantNCC(track.kinBuffer, peer.imuBuffer, /*maxLag=*/3);
      kinScores.set(peerId, sKin);
      if (sKin > maxKinAcrossPeers) maxKinAcrossPeers = sKin;

      const sLos = computeMutualSightScore(track, peer, selfImu);
      const sAct = computeActionSyncScore(track, peer, nowMs);
      const sReid = computeOnlineReIDScore(track, peer.reidGallery);

      // Dynamic weights: boost Re-ID once gallery is bootstrapped, rely on Kin/LoS at cold-start
      const hasGallery = peer.reidGallery.size > 0;
      const wKin  = hasGallery ? 0.35 : 0.55;
      const wLos  = hasGallery ? 0.15 : 0.25;
      const wAct  = 0.20;
      const wReid = hasGallery ? 0.30 : 0.00;

      const deltaL = wKin * sKin + wLos * sLos + wAct * sAct + wReid * sReid;
      const prevL = track.logOdds.get(peerId) ?? 0.0;
      track.logOdds.set(peerId, clamp(GAMMA * prevL + 2.2 * deltaL, -L_MAX, L_MAX));
    }

    // Bystander evidence: not holding phone + moving differently from ALL peers
    const isMoving = track.kinBuffer.variance() > MOTION_VAR_THRESH;
    let deltaNull = 0.0;
    if (track.phoneUpScore < 0.25) deltaNull += 0.35;
    else if (track.phoneUpScore > 0.70) deltaNull -= 0.45;
    if (isMoving && maxKinAcrossPeers < 0.15) deltaNull += 0.40;

    const prevNull = track.logOdds.get('NULL') ?? 0.0;
    track.logOdds.set('NULL', clamp(GAMMA * prevNull + deltaNull, -L_MAX, L_MAX));
  }

  // B. Global 1-to-1 Assignment via Hungarian Algorithm (with Null Columns)
  const assignments = solveHungarianWithNullClass(tracks, peers);

  // C. Online Self-Bootstrapping Re-ID & Compass Bias Learning
  for (const [trackId, res] of assignments) {
    if (res.assignedPeer !== 'NULL' && res.posterior > 0.85 && res.margin > 0.25) {
      const track = getTrack(trackId);
      const peer = peers.get(res.assignedPeer)!;

      // Update indoor compass bias online during mutual sighting
      if (track.facingScore > 0.70 && peer.latest.seeingTarget) {
        updateCircularCompassBias(peer, selfImu.headingRad, track.bearingRad, /*alpha=*/0.05);
      }

      // Harvest & broadcast 64B compressed OSNet signature if unoccluded enough
      if (track.osnetEmbedding && track.maskCoverageRatio > 0.55) {
        const updated = peer.reidGallery.addView(track.osnetEmbedding, track.labSignature);
        if (updated) {
          broadcastPeerReIDSignature(res.assignedPeer, track.osnetEmbedding, track.labSignature, res.posterior);
        }
      }
    }
  }

  // D. Resolve any Pending Cold-Start Retroactive Shots (< 1.5s old)
  resolvePendingRetroactiveShots(assignments, nowMs);
  return assignments;
}
```

---

## 5. Analisi di Complessità & Invulcro Prestazionale Atteso (Valutazione Onesta)

### 5.1 Complessità Computazionale per Tick CV (20 Hz)
| Modulo | Complessità | Costo Medio Stimato (Mid-High Mobile) | Dove Esegue |
| :--- | :--- | :--- | :--- |
| WGSL Preprocess + `YOLO26n-seg` | $O(H W C)$ | `14,3 ms` | WebGPU (Shared Device) |
| WGSL Bilateral Edge Tightening | $O(K_{\text{vis}} \cdot H_{\text{m}} W_{\text{m}} \cdot r^2)$ | `0,5 ms` | WebGPU Compute |
| ROI `YOLO26n-pose` (max 2 target) | $O(2 \cdot 256 \cdot 192)$ | `4,5 ms` | WebGPU (Shared Device) |
| ByteTrack + Ego-Motion + `Z-MIF` NCC | $O(K \cdot N \cdot W \cdot L_{\text{lag}})$ | `1,8 ms` | Web Worker (CPU) |
| Hungarian Assignment | $O((K + N)^3)$ con $K,N \le 12$ | `0,15 ms` | Web Worker (CPU) |
| `OSNet-x0.25` (1 crop ogni 6–7 tick) | Amortizzato | `0,5 ms` avg (`3,5 ms` picco) | WebGPU (Async Slot) |
| `Depth Anything V2 Small` (5 Hz) | Amortizzato | `2,5 ms` avg (`10,0 ms` picco) | WebGPU (Async Slot) |
| **Totale Tick CV Attivo** | — | **`19,3 ms` GPU + `2,0 ms` CPU** | **Duty Cycle GPU Totale: `~62,7%`** (incl. Render 60 Hz) |

### 5.2 Invulcro di Accuratezza Atteso per Scenario (Senza Calibrazione)

| Scenario Operativo | Accuratezza Occlusione Divano/Coperture | Accuratezza Identificazione (`Z-MIF`) | Note Operative & Limiti Reali |
| :--- | :--- | :--- | :--- |
| **1v1 Casa / Giardino (senza passanti)** | **96–98%** | **98–99%** | Il filtro `phoneUp` + 1 solo peer attivo azzera quasi ogni ambiguità fin dal secondo `0,5`. |
| **1v1 Parco (con passanti estranei)** | **95–97%** | **93–97%** | I passanti vengono scartati dalla Classe Nulla $\varnothing$ (niente postura telefono + moto scorrelato). |
| **3–6 Amici in movimento (dopo 3–5 s di gioco)** | **94–97%** | **90–96%** | Dopo il primo scambio/sporgimento, il Re-ID condiviso `OSNet-x0.25` stabilizza il riconoscimento anche da fermi. |
| **Cold-Start 0–2 s: 4+ amici immobili vestiti identici** | **95–97%** | **40–60%** (finestra risolta via *Retroactive Lock* appena si muovono) | **Limite fisico-informativo dichiarato:** senza moto, sparo o abiti distinti, nessuna camera senza UWB può distinguere cloni immobili all'istante zero. |
| **Scarsa luminosità (< 20 lux) o forte controluce** | **80–88%** | **82–90%** | Il colore Lab degrada, ma i canali `S_kin` (IMU) e `S_los` continuano a funzionare invariati; consigliato alert UX *"Luce insufficiente"*. |

---
*Prosegui all'architettura di sistema WebGPU Zero-Copy, rendering 3D e protocollo binario WebRTC in [03-system-architecture-and-webrtc.md](./03-system-architecture-and-webrtc.md).*
