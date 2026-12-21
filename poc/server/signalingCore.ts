export interface SignalingSocket {
  send(data: string): void;
  readyState?: number;
}

export interface RoomPeerInfo {
  peerId: number;
  callsign: string;
  role: 'host' | 'guest';
}

interface InternalPeer extends RoomPeerInfo {
  socket: SignalingSocket;
}

interface RoomState {
  code: string;
  hostPeerId: number;
  maxPeers: number;
  nextPeerId: number;
  createdAtMs: number;
  peers: Map<number, InternalPeer>;
}

export type ClientSignalMessage =
  | { type: 'create_room'; callsign?: string; maxPeers?: number }
  | { type: 'join_room'; roomCode: string; callsign?: string }
  | { type: 'leave_room' }
  | { type: 'signal_offer'; toPeerId: number; sdp: unknown }
  | { type: 'signal_answer'; toPeerId: number; sdp: unknown }
  | { type: 'signal_ice'; toPeerId: number; candidate: unknown }
  | { type: 'ping'; ts?: number };

export type ServerSignalMessage =
  | {
      type: 'room_created';
      roomCode: string;
      peerId: number;
      role: 'host';
      hostPeerId: number;
      peers: RoomPeerInfo[];
    }
  | {
      type: 'room_joined';
      roomCode: string;
      peerId: number;
      role: 'guest';
      hostPeerId: number;
      peers: RoomPeerInfo[];
    }
  | {
      type: 'peer_joined';
      roomCode: string;
      peer: RoomPeerInfo;
    }
  | {
      type: 'peer_left';
      roomCode: string;
      peerId: number;
      wasHost: boolean;
      newHostPeerId: number | null;
    }
  | { type: 'signal_offer'; fromPeerId: number; sdp: unknown }
  | { type: 'signal_answer'; fromPeerId: number; sdp: unknown }
  | { type: 'signal_ice'; fromPeerId: number; candidate: unknown }
  | { type: 'pong'; ts?: number }
  | { type: 'error'; code: string; message: string };

const ROOM_ALPHABET = 'ABCDEFGHJKLMNPQRSTUVWXYZ23456789';

/**
 * Lightweight, zero-dependency WebRTC Signaling Room Hub.
 * Handles ONLY lobby room creation (4-char codes), peer discovery, and SDP/ICE relay.
 * Zero gameplay packets ever touch this server once WebRTC DataChannels open.
 */
export class SignalingRoomHub {
  private rooms = new Map<string, RoomState>();
  private socketToMembership = new Map<SignalingSocket, { roomCode: string; peerId: number }>();

  public getRoomCount(): number {
    return this.rooms.size;
  }

  public getRoomPeers(roomCode: string): RoomPeerInfo[] {
    const room = this.rooms.get(roomCode.toUpperCase());
    if (!room) return [];
    return Array.from(room.peers.values()).map(({ peerId, callsign, role }) => ({
      peerId,
      callsign,
      role,
    }));
  }

  public handleRawMessage(socket: SignalingSocket, raw: string): void {
    let msg: ClientSignalMessage;
    try {
      msg = JSON.parse(raw) as ClientSignalMessage;
    } catch {
      this.send(socket, {
        type: 'error',
        code: 'INVALID_JSON',
        message: 'Messaggio di signaling non valido.',
      });
      return;
    }

    if (!msg || typeof msg.type !== 'string') {
      this.send(socket, {
        type: 'error',
        code: 'INVALID_MSG',
        message: 'Tipo messaggio mancante.',
      });
      return;
    }

    switch (msg.type) {
      case 'ping':
        this.send(socket, { type: 'pong', ts: msg.ts });
        break;
      case 'create_room':
        this.handleCreateRoom(socket, msg.callsign, msg.maxPeers);
        break;
      case 'join_room':
        this.handleJoinRoom(socket, msg.roomCode, msg.callsign);
        break;
      case 'leave_room':
        this.handleDisconnect(socket);
        break;
      case 'signal_offer':
      case 'signal_answer':
      case 'signal_ice':
        this.handleRelay(socket, msg);
        break;
      default:
        this.send(socket, {
          type: 'error',
          code: 'UNKNOWN_TYPE',
          message: 'Comando signaling sconosciuto.',
        });
    }
  }

  public handleDisconnect(socket: SignalingSocket): void {
    const membership = this.socketToMembership.get(socket);
    if (!membership) return;
    this.socketToMembership.delete(socket);

    const room = this.rooms.get(membership.roomCode);
    if (!room) return;

    const leaving = room.peers.get(membership.peerId);
    room.peers.delete(membership.peerId);
    if (!leaving) return;

    if (room.peers.size === 0) {
      this.rooms.delete(room.code);
      return;
    }

    const wasHost = room.hostPeerId === membership.peerId;
    let newHostPeerId: number | null = room.hostPeerId;
    if (wasHost) {
      // Promote earliest remaining peer so match can recover cleanly
      const promoted = room.peers.values().next().value as InternalPeer | undefined;
      if (promoted) {
        promoted.role = 'host';
        room.hostPeerId = promoted.peerId;
        newHostPeerId = promoted.peerId;
      } else {
        newHostPeerId = null;
      }
    }

    for (const peer of room.peers.values()) {
      this.send(peer.socket, {
        type: 'peer_left',
        roomCode: room.code,
        peerId: membership.peerId,
        wasHost,
        newHostPeerId,
      });
    }
  }

  private handleCreateRoom(socket: SignalingSocket, rawCallsign?: string, maxPeers = 4): void {
    // Cleanly detach if socket was already in another room
    this.handleDisconnect(socket);

    const code = this.generateUniqueCode();
    const clampedMax = Math.max(2, Math.min(8, Math.floor(maxPeers || 4)));
    const callsign = this.sanitizeCallsign(rawCallsign, 'HOST-1');

    const hostPeer: InternalPeer = {
      peerId: 1,
      callsign,
      role: 'host',
      socket,
    };

    const room: RoomState = {
      code,
      hostPeerId: 1,
      maxPeers: clampedMax,
      nextPeerId: 2,
      createdAtMs: Date.now(),
      peers: new Map([[1, hostPeer]]),
    };

    this.rooms.set(code, room);
    this.socketToMembership.set(socket, { roomCode: code, peerId: 1 });

    this.send(socket, {
      type: 'room_created',
      roomCode: code,
      peerId: 1,
      role: 'host',
      hostPeerId: 1,
      peers: [{ peerId: 1, callsign, role: 'host' }],
    });
  }

  private handleJoinRoom(socket: SignalingSocket, rawCode: string, rawCallsign?: string): void {
    this.handleDisconnect(socket);

    const code = (rawCode || '').trim().toUpperCase();
    if (code.length !== 4) {
      this.send(socket, {
        type: 'error',
        code: 'INVALID_CODE',
        message: 'Inserisci un codice stanza valido di 4 caratteri.',
      });
      return;
    }

    const room = this.rooms.get(code);
    if (!room) {
      this.send(socket, {
        type: 'error',
        code: 'ROOM_NOT_FOUND',
        message: `Stanza ${code} non trovata o scaduta.`,
      });
      return;
    }

    if (room.peers.size >= room.maxPeers) {
      this.send(socket, {
        type: 'error',
        code: 'ROOM_FULL',
        message: `Stanza ${code} al completo (${room.maxPeers}/${room.maxPeers}).`,
      });
      return;
    }

    const peerId = room.nextPeerId;
    room.nextPeerId = room.nextPeerId >= 250 ? 2 : room.nextPeerId + 1;
    const callsign = this.sanitizeCallsign(rawCallsign, `PLAYER-${peerId}`);

    const newPeer: InternalPeer = {
      peerId,
      callsign,
      role: 'guest',
      socket,
    };

    const existingPeers = this.getRoomPeers(code);
    room.peers.set(peerId, newPeer);
    this.socketToMembership.set(socket, { roomCode: code, peerId });

    // Notify joiner with all existing peers so it can initiate or await WebRTC offers
    this.send(socket, {
      type: 'room_joined',
      roomCode: code,
      peerId,
      role: 'guest',
      hostPeerId: room.hostPeerId,
      peers: [...existingPeers, { peerId, callsign, role: 'guest' }],
    });

    // Broadcast arrival to existing peers in room
    for (const peer of room.peers.values()) {
      if (peer.peerId === peerId) continue;
      this.send(peer.socket, {
        type: 'peer_joined',
        roomCode: code,
        peer: { peerId, callsign, role: 'guest' },
      });
    }
  }

  private handleRelay(
    socket: SignalingSocket,
    msg:
      | { type: 'signal_offer'; toPeerId: number; sdp: unknown }
      | { type: 'signal_answer'; toPeerId: number; sdp: unknown }
      | { type: 'signal_ice'; toPeerId: number; candidate: unknown },
  ): void {
    const membership = this.socketToMembership.get(socket);
    if (!membership) {
      this.send(socket, {
        type: 'error',
        code: 'NOT_IN_ROOM',
        message: 'Non sei connesso a nessuna stanza.',
      });
      return;
    }

    const room = this.rooms.get(membership.roomCode);
    const target = room?.peers.get(msg.toPeerId);
    if (!target) {
      this.send(socket, {
        type: 'error',
        code: 'PEER_NOT_FOUND',
        message: `Peer ${msg.toPeerId} non presente nella stanza.`,
      });
      return;
    }

    if (msg.type === 'signal_offer') {
      this.send(target.socket, {
        type: 'signal_offer',
        fromPeerId: membership.peerId,
        sdp: msg.sdp,
      });
    } else if (msg.type === 'signal_answer') {
      this.send(target.socket, {
        type: 'signal_answer',
        fromPeerId: membership.peerId,
        sdp: msg.sdp,
      });
    } else {
      this.send(target.socket, {
        type: 'signal_ice',
        fromPeerId: membership.peerId,
        candidate: msg.candidate,
      });
    }
  }

  private generateUniqueCode(): string {
    for (let attempt = 0; attempt < 64; attempt++) {
      let code = '';
      for (let i = 0; i < 4; i++) {
        code += ROOM_ALPHABET[Math.floor(Math.random() * ROOM_ALPHABET.length)];
      }
      if (!this.rooms.has(code)) return code;
    }
    // Deterministic fallback scan if somehow unlucky
    return 'AR26';
  }

  private sanitizeCallsign(raw: string | undefined, fallback: string): string {
    const clean = (raw || '')
      .trim()
      .replace(/[^a-zA-Z0-9 _-]/g, '')
      .slice(0, 14);
    return clean.length > 0 ? clean : fallback;
  }

  private send(socket: SignalingSocket, payload: ServerSignalMessage): void {
    if (typeof socket.readyState === 'number' && socket.readyState !== 1) return;
    try {
      socket.send(JSON.stringify(payload));
    } catch {
      // Socket closed mid-flight
    }
  }
}
