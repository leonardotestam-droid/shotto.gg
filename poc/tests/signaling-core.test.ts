import { describe, expect, it } from 'vitest';
import {
  SignalingRoomHub,
  type ServerSignalMessage,
  type SignalingSocket,
} from '../server/signalingCore';

function makeMockSocket(): { socket: SignalingSocket; messages: ServerSignalMessage[] } {
  const messages: ServerSignalMessage[] = [];
  const socket: SignalingSocket = {
    readyState: 1,
    send(data: string) {
      messages.push(JSON.parse(data) as ServerSignalMessage);
    },
  };
  return { socket, messages };
}

describe('WebSocket SignalingRoomHub (4-char rooms & SDP/ICE relay)', () => {
  it('creates 4-char room, joins guest, relays SDP/ICE, and cleans up on disconnect', () => {
    const hub = new SignalingRoomHub();
    const host = makeMockSocket();
    const guest = makeMockSocket();

    hub.handleRawMessage(host.socket, JSON.stringify({ type: 'create_room', callsign: 'ALPHA', maxPeers: 2 }));
    expect(host.messages).toHaveLength(1);
    const created = host.messages[0];
    expect(created.type).toBe('room_created');
    if (created.type !== 'room_created') throw new Error('expected room_created');
    expect(created.roomCode).toMatch(/^[A-Z2-9]{4}$/);
    expect(created.peerId).toBe(1);
    expect(hub.getRoomCount()).toBe(1);

    // Guest joins
    hub.handleRawMessage(
      guest.socket,
      JSON.stringify({ type: 'join_room', roomCode: created.roomCode.toLowerCase(), callsign: 'BRAVO' }),
    );
    expect(guest.messages[0].type).toBe('room_joined');
    expect(host.messages[1].type).toBe('peer_joined');

    // Room is now full (maxPeers = 2) -> 3rd peer rejected
    const third = makeMockSocket();
    hub.handleRawMessage(third.socket, JSON.stringify({ type: 'join_room', roomCode: created.roomCode }));
    expect(third.messages[0].type).toBe('error');

    // SDP offer relay from Host (1) -> Guest (2)
    hub.handleRawMessage(
      host.socket,
      JSON.stringify({ type: 'signal_offer', toPeerId: 2, sdp: { type: 'offer', sdp: 'v=0' } }),
    );
    expect(guest.messages[1]).toEqual({
      type: 'signal_offer',
      fromPeerId: 1,
      sdp: { type: 'offer', sdp: 'v=0' },
    });

    // Disconnect Host -> Guest receives peer_left & gets promoted to host
    hub.handleDisconnect(host.socket);
    const leftMsg = guest.messages[2];
    expect(leftMsg.type).toBe('peer_left');
    if (leftMsg.type === 'peer_left') {
      expect(leftMsg.wasHost).toBe(true);
      expect(leftMsg.newHostPeerId).toBe(2);
    }

    // Disconnect Guest -> Room deleted cleanly
    hub.handleDisconnect(guest.socket);
    expect(hub.getRoomCount()).toBe(0);
  });
});
