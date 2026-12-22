import QRCode from 'qrcode';

export interface LobbyCallbacks {
  onCreateRoom: (callsign: string) => Promise<void>;
  onJoinRoom: (roomCode: string, callsign: string) => Promise<void>;
  onStartSoloPractice: (callsign: string) => Promise<void>;
  onEnterArena: () => void;
  onCancelRoom: () => void;
  onCloseLobby: () => void;
}

/**
 * Unified 1v1-Only Entry & QR Lobby Controller (SHOTTO.GG — Leonida Tactical Noir).
 *
 * - App starts directly in this 1v1 PvP lobby (no solo/offline mode).
 * - First tap on Create or Join unlocks Camera, IMU 60 Hz, Audio & WebGPU immediately.
 * - Auto-detects `?room=XXXX` invite links, promotes one-tap join CTA, and resolves LAN IPv4
 *   via `/api/lan-info` so QR codes generated on localhost work seamlessly on smartphones.
 */
export class LobbyController {
  private overlayEl = document.getElementById('lobby-overlay') as HTMLElement;
  private entryPanelEl = document.getElementById('lobby-entry-panel') as HTMLElement;
  private roomPanelEl = document.getElementById('lobby-room-panel') as HTMLElement;
  private callsignInputEl = document.getElementById('lobby-callsign') as HTMLInputElement;
  private roomInputEl = document.getElementById('lobby-room-input') as HTMLInputElement;
  private createBtnEl = document.getElementById('btn-lobby-create') as HTMLButtonElement;
  private joinBtnEl = document.getElementById('btn-lobby-join') as HTMLButtonElement;
  private soloBtnEl = document.getElementById('btn-lobby-solo') as HTMLButtonElement | null;
  private closeBtnEl = document.getElementById('btn-lobby-close') as HTMLButtonElement;
  private inviteBannerEl = document.getElementById('lobby-invite-banner') as HTMLElement;
  private inviteTextEl = document.getElementById('lobby-invite-text') as HTMLElement;
  private dividerTextEl = document.getElementById('lobby-divider-text') as HTMLElement | null;
  private codeDisplayEl = document.getElementById('lobby-code-display') as HTMLElement;
  private qrCanvasEl = document.getElementById('lobby-qr-canvas') as HTMLCanvasElement;
  private statusEl = document.getElementById('lobby-status') as HTMLElement;
  private copyBtn = document.getElementById('btn-lobby-copy') as HTMLButtonElement;
  private rosterHostEl = document.getElementById('lobby-roster-host') as HTMLElement;
  private rosterGuestEl = document.getElementById('lobby-roster-guest') as HTMLElement;
  private rosterGuestSlotEl = document.getElementById('lobby-roster-guest-slot') as HTMLElement;

  private activeShareUrl = '';
  private cachedLanIp: string | null = null;
  private roomActive = false;
  private busy = false;

  constructor(private callbacks: LobbyCallbacks) {
    this.initDefaultCallsign();
    this.bindEvents();
    void this.fetchLanIp();
  }

  public getInviteRoomFromUrl(): string | null {
    const params = new URLSearchParams(window.location.search);
    const room = params.get('room')?.trim().toUpperCase() ?? '';
    return /^[A-Z0-9]{4}$/.test(room) ? room : null;
  }

  public getCallsign(): string {
    const clean = (this.callsignInputEl?.value || '').trim().toUpperCase().slice(0, 12);
    return clean || 'PLAYER';
  }

  public setRoomActive(active: boolean): void {
    this.roomActive = active;
    this.closeBtnEl?.classList.toggle('hidden', !active);
    this.overlayEl?.classList.toggle('is-room-active', active);
  }

  public setBusy(busy: boolean): void {
    this.busy = busy;
    if (this.createBtnEl) this.createBtnEl.disabled = busy;
    if (this.joinBtnEl) this.joinBtnEl.disabled = busy;
    if (this.soloBtnEl) this.soloBtnEl.disabled = busy;
    this.statusEl?.classList.toggle('is-busy', busy);
  }

  public open(prefillRoomCode?: string | null): void {
    this.overlayEl.classList.remove('hidden');
    if (prefillRoomCode) {
      const code = prefillRoomCode.toUpperCase();
      this.roomInputEl.value = code;
      this.entryPanelEl.classList.add('invite-mode');
      this.inviteBannerEl?.classList.remove('hidden');
      if (this.inviteTextEl) {
        this.inviteTextEl.textContent = `INVITO DIRETTO • STANZA ${code}`;
      }
      if (this.dividerTextEl) {
        this.dividerTextEl.textContent = 'OPPURE CREA UNA NUOVA STANZA';
      }
      if (this.joinBtnEl) {
        this.joinBtnEl.textContent = `ENTRA ${code}`;
      }
      this.setStatus(`Invito stanza ${code} pronto — un tap per attivare camera e unirti.`);
    }
  }

  public close(): void {
    this.overlayEl.classList.add('hidden');
  }

  public isOpen(): boolean {
    return !this.overlayEl.classList.contains('hidden');
  }

  public setStatus(msg: string): void {
    if (this.statusEl) {
      this.statusEl.textContent = msg;
    }
  }

  public showEntryPanel(): void {
    this.setBusy(false);
    this.entryPanelEl.classList.remove('hidden');
    this.roomPanelEl.classList.add('hidden');
    this.setRoomActive(false);
  }

  public updateRoster(hostName: string, guestName: string | null, guestConnected = false): void {
    if (this.rosterHostEl) {
      this.rosterHostEl.textContent = hostName;
    }
    if (this.rosterGuestEl) {
      this.rosterGuestEl.textContent = guestName ?? 'In attesa...';
    }
    if (this.rosterGuestSlotEl) {
      this.rosterGuestSlotEl.classList.toggle('roster-slot--ready', Boolean(guestName && guestConnected));
      this.rosterGuestSlotEl.classList.toggle('roster-slot--joining', Boolean(guestName && !guestConnected));
      this.rosterGuestSlotEl.classList.toggle('roster-slot--waiting', !guestName);
    }
  }

  public async showRoomQr(roomCode: string, isHost: boolean): Promise<void> {
    this.setBusy(false);
    this.setRoomActive(true);
    this.entryPanelEl.classList.add('hidden');
    this.roomPanelEl.classList.remove('hidden');
    this.codeDisplayEl.textContent = roomCode;

    const shareUrl = await this.buildShareUrl(roomCode);
    this.activeShareUrl = shareUrl;

    try {
      await QRCode.toCanvas(this.qrCanvasEl, shareUrl, {
        width: 168,
        margin: 2,
        errorCorrectionLevel: 'M',
        color: {
          dark: '#0a0e17',
          light: '#ffffff',
        },
      });
    } catch {
      // Fallback if canvas blocked
    }

    this.setStatus(
      isHost
        ? `Stanza ${roomCode} pronta — fai scansionare il QR o condividi il codice.`
        : `Connesso alla stanza ${roomCode} — apertura duello WebRTC P2P...`,
    );
  }

  private initDefaultCallsign(): void {
    const inviteRoom = this.getInviteRoomFromUrl();
    this.callsignInputEl.value = inviteRoom ? 'BRAVO' : 'ALPHA';
  }

  private bindEvents(): void {
    this.closeBtnEl?.addEventListener('click', () => {
      if (!this.roomActive) return;
      this.close();
      this.callbacks.onCloseLobby();
    });

    this.createBtnEl?.addEventListener('click', () => {
      if (this.busy) return;
      this.setBusy(true);
      this.setStatus('Attivazione fotocamera & creazione stanza...');
      void this.callbacks.onCreateRoom(this.getCallsign()).finally(() => {
        if (!this.roomActive) this.setBusy(false);
      });
    });

    this.joinBtnEl?.addEventListener('click', () => {
      if (this.busy) return;
      const code = this.roomInputEl.value.trim().toUpperCase();
      if (code.length !== 4) {
        this.setStatus('Inserisci un codice stanza valido di 4 caratteri.');
        return;
      }
      this.setBusy(true);
      this.setStatus(`Attivazione fotocamera & connessione a ${code}...`);
      void this.callbacks.onJoinRoom(code, this.getCallsign()).finally(() => {
        if (!this.roomActive) this.setBusy(false);
      });
    });

    this.soloBtnEl?.addEventListener('click', () => {
      if (this.busy) return;
      this.setBusy(true);
      this.setStatus('Avvio Arena Allenamento Solo (AI live)...');
      void this.callbacks.onStartSoloPractice(this.getCallsign()).finally(() => {
        this.setBusy(false);
      });
    });

    this.roomInputEl?.addEventListener('input', () => {
      const val = this.roomInputEl.value.trim().toUpperCase();
      if (this.entryPanelEl.classList.contains('invite-mode') && this.joinBtnEl) {
        this.joinBtnEl.textContent = val.length === 4 ? `ENTRA ${val}` : 'UNISCITI';
      }
    });

    this.roomInputEl?.addEventListener('keydown', (e) => {
      if (e.key === 'Enter') {
        this.joinBtnEl?.click();
      }
    });

    document.getElementById('btn-lobby-enter')?.addEventListener('click', () => {
      if (!this.roomActive) return;
      this.callbacks.onEnterArena();
    });

    document.getElementById('btn-lobby-cancel')?.addEventListener('click', () => {
      this.showEntryPanel();
      this.setStatus('');
      this.callbacks.onCancelRoom();
    });

    this.copyBtn?.addEventListener('click', async () => {
      if (!this.activeShareUrl) return;
      try {
        await navigator.clipboard.writeText(this.activeShareUrl);
        this.copyBtn.classList.add('is-copied');
        this.copyBtn.textContent = '✓ COPIATO';
        window.setTimeout(() => {
          this.copyBtn.classList.remove('is-copied');
          this.copyBtn.textContent = 'COPIA LINK';
        }, 1800);
      } catch {
        this.setStatus(`Link invito: ${this.activeShareUrl}`);
      }
    });
  }

  private async fetchLanIp(): Promise<void> {
    try {
      const res = await fetch('/api/lan-info', { cache: 'no-store' });
      if (!res.ok) return;
      const data = (await res.json()) as { primaryLanIp?: string | null };
      this.cachedLanIp = data.primaryLanIp ?? null;
    } catch {
      this.cachedLanIp = null;
    }
  }

  private async buildShareUrl(roomCode: string): Promise<string> {
    if (!this.cachedLanIp) {
      await this.fetchLanIp();
    }
    const { protocol, hostname, port } = window.location;
    const isLocalHost = hostname === 'localhost' || hostname === '127.0.0.1';
    const host = isLocalHost && this.cachedLanIp ? this.cachedLanIp : hostname;
    const portSuffix = port ? `:${port}` : '';
    return `${protocol}//${host}${portSuffix}/?room=${roomCode}`;
  }
}
