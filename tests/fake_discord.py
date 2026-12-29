"""A small Discord that runs on this machine: REST, gateway, voice gateway and an encrypted voice server.

VibeBot connects to it with the unmodified discord.py, so tests cover what mocks cannot: slash commands
arriving as interactions, the voice handshake, RTP, transport encryption and the DAVE end-to-end encryption,
in both directions. Members of the fake server speak real Opus and hear what the bot really sends.
"""

import asyncio
import json
import os
import struct
import time
from contextlib import asynccontextmanager

import davey
import discord
import nacl.secret
import numpy as np
from aiohttp import WSMsgType, web
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec

from vibebot.receive import SILENCE

BOT_ID = 1000
GUILD_ID = 2000
TEXT_CHANNEL_ID = 3000
VOICE_CHANNEL_ID = 3001
OTHER_VOICE_CHANNEL_ID = 3002
MODE = "aead_xchacha20_poly1305_rtpsize"
FRAME = discord.opus.Encoder.FRAME_SIZE


def _json(data, status: int = 200) -> web.Response:
    # discord.py only parses JSON when the content type has no charset
    return web.Response(
        body=json.dumps(data).encode(), status=status, headers={"Content-Type": "application/json"}
    )


def _vector(data: bytes) -> bytes:
    """MLS variable-length vector (RFC 9420 2.1.2)."""
    if len(data) < 64:
        return bytes([len(data)]) + data
    if len(data) < 16384:
        return struct.pack(">H", len(data) | 0x4000) + data
    return struct.pack(">I", len(data) | 0x80000000) + data


class ExternalSender:
    """Discord's role in the MLS group: it signs the proposals that add people."""

    def __init__(self):
        self._key = ec.generate_private_key(ec.SECP256R1())
        public = self._key.public_key().public_bytes(
            serialization.Encoding.X962, serialization.PublicFormat.UncompressedPoint
        )
        self.package = _vector(public) + b"\x00\x01" + _vector(b"\x00")

    def add(self, key_package: bytes, epoch: int) -> bytes:
        content = _vector(struct.pack(">Q", VOICE_CHANNEL_ID)) + struct.pack(">Q", epoch)
        content += b"\x02" + struct.pack(">I", 0) + _vector(b"")  # external sender 0, no extra data
        content += b"\x02" + b"\x00\x01" + key_package  # a proposal, of type add
        message = b"\x00\x01\x00\x01" + content  # MLS 1.0, public message
        signed = _vector(b"MLS 1.0 FramedContentTBS") + _vector(message)
        return _vector(message + _vector(self._key.sign(signed, ec.ECDSA(hashes.SHA256()))))


class Member:
    """Somebody in the fake server. `heard` is everything the bot said to them, on a real timeline."""

    def __init__(self, server: "FakeDiscord", user_id: int, name: str, bot: bool = False):
        self.server, self.id, self.name, self.bot = server, user_id, name, bot
        self.channel_id: int | None = None
        self.ssrc = user_id + 50_000
        self.padding = b""  # some clients pad their packets
        self.dave: davey.DaveSession | None = None
        self._sequence = 0
        self._timestamp = 0
        self._encoder = discord.opus.Encoder()

    def payload(self) -> dict:
        user = {
            "id": str(self.id),
            "username": self.name,
            "discriminator": "0",
            "avatar": None,
            "bot": self.bot,
        }
        return {"user": user, "roles": [], "joined_at": "2026-01-01T00:00:00+00:00", "deaf": False,
                "mute": False, "flags": 0}  # fmt: skip

    def voice_state(self) -> dict:
        return {"guild_id": str(GUILD_ID), "channel_id": self.channel_id and str(self.channel_id),
                "user_id": str(self.id), "member": self.payload(), "session_id": f"session-{self.id}",
                "deaf": False, "mute": False, "self_deaf": False, "self_mute": False, "self_video": False,
                "suppress": False, "request_to_speak_timestamp": None}  # fmt: skip

    async def join(self, channel_id: int = VOICE_CHANNEL_ID) -> None:
        self.channel_id = channel_id
        await self.server.dispatch("VOICE_STATE_UPDATE", self.voice_state())
        await self.server.voice_member_joined(self)

    async def leave(self) -> None:
        self.channel_id = None
        self.dave = None
        await self.server.dispatch("VOICE_STATE_UPDATE", self.voice_state())
        await self.server.voice_send({"op": 13, "d": {"user_id": str(self.id)}})

    async def speak(self, pcm: bytes, encrypt: bool = True) -> None:
        """Say 48 kHz stereo PCM in real time, then close the microphone like the Discord client does."""
        await self.server.voice_send(
            {"op": 5, "d": {"user_id": str(self.id), "ssrc": self.ssrc, "speaking": 1}}
        )
        frames = [pcm[i : i + FRAME].ljust(FRAME, b"\0") for i in range(0, len(pcm), FRAME)]
        packets = [self._encoder.encode(f, discord.opus.Encoder.SAMPLES_PER_FRAME) for f in frames]
        start = time.monotonic()
        for i, opus in enumerate([*packets, *[SILENCE] * 5]):
            await asyncio.sleep(max(0, start + i * 0.02 - time.monotonic()))
            if encrypt and self.dave:
                opus = self.dave.encrypt_opus(opus)
            self.server.send_rtp(self._rtp_header(), opus + self.padding)

    def _rtp_header(self) -> bytes:
        self._sequence = (self._sequence + 1) & 0xFFFF
        self._timestamp += discord.opus.Encoder.SAMPLES_PER_FRAME
        # The extension bit and header that real clients send for the audio level
        return (
            struct.pack(
                ">BBHII", 0xB0 if self.padding else 0x90, 0x78, self._sequence, self._timestamp, self.ssrc
            )
            + b"\xbe\xde\x00\x01"
        )

    async def command(self, name: str, **options) -> list[str]:
        """Use a slash command and return everything the bot answers with."""
        return await self.server.interaction(self, name, options)


class FakeDiscord:
    def __init__(self):
        self.started = time.monotonic()
        self.members: dict[int, Member] = {}
        self.bot = self.add_member("VibeBot", user_id=BOT_ID, bot=True)
        self.messages: list[str] = []  # posted in the text channel
        self.commands: list[dict] = []
        self._ids = iter(range(10_000, 10_000_000))
        self._gateway: web.WebSocketResponse | None = None
        self._sequence = 0
        self._replies: dict[str, asyncio.Queue] = {}
        # voice
        self.voice_connected = asyncio.Event()
        self._voice: web.WebSocketResponse | None = None
        self._voice_sequence = 0
        self._udp: asyncio.DatagramTransport | None = None
        self._bot_address = None
        self._box = nacl.secret.Aead(os.urandom(32))
        self._nonce = 0
        self._sender = ExternalSender()
        self._group: davey.DaveSession | None = None  # the member who commits changes for the group
        self._transition = 0
        self.dave_failures = 0
        self.permissions = 2**50 - 1
        self.recording = bytearray()  # the bot's audio as heard in the channel, 48 kHz stereo
        self.recording_started = 0.0
        self._decoder = discord.opus.Decoder()

    def add_member(self, name: str, user_id: int | None = None, bot: bool = False) -> Member:
        user_id = user_id or 1000 + len(self.members)
        member = self.members[user_id] = Member(self, user_id, name, bot)
        return member

    # -- running -----------------------------------------------------------------------------------

    @asynccontextmanager
    async def run(self, monkeypatch):
        app = web.Application()
        app.router.add_get("/gateway/", self._serve_gateway)
        app.router.add_get("/voice/", self._serve_voice)
        app.router.add_route("*", "/api/{path:.*}", self._serve_api)
        runner = web.AppRunner(app, shutdown_timeout=0.1)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        self.port = runner.addresses[0][1]
        self._udp, _ = await asyncio.get_running_loop().create_datagram_endpoint(
            lambda: _VoiceServer(self), local_addr=("127.0.0.1", 0)
        )

        base = f"127.0.0.1:{self.port}"
        monkeypatch.setattr(discord.http.Route, "BASE", f"http://{base}/api")
        gateway = discord.gateway.DiscordWebSocket
        monkeypatch.setattr(
            gateway, "DEFAULT_GATEWAY", type(gateway.DEFAULT_GATEWAY)(f"ws://{base}/gateway/")
        )
        ws_connect = discord.http.HTTPClient.ws_connect

        async def without_tls(http, url, **options):
            return await ws_connect(http, str(url).replace("wss://", "ws://"), **options)

        monkeypatch.setattr(discord.http.HTTPClient, "ws_connect", without_tls)
        try:
            yield self
        finally:
            self._udp.close()
            await runner.cleanup()

    # -- REST --------------------------------------------------------------------------------------

    async def _serve_api(self, request: web.Request) -> web.Response:
        path = request.match_info["path"]
        body = {}
        if request.content_type == "application/json" and request.can_read_body:
            body = await request.json()
        elif request.content_type.startswith("multipart/"):
            form = await request.post()
            body = json.loads(form["payload_json"])
        parts = path.split("/")
        if path == "users/@me":
            return _json(self.bot.payload()["user"])
        if path == "oauth2/applications/@me":
            user = self.bot.payload()["user"]
            return _json({"id": str(BOT_ID), "name": "VibeBot", "description": "", "icon": None,
                                      "bot_public": True, "bot_require_code_grant": False, "verify_key": "",
                                      "owner": user, "team": None, "flags": 0})  # fmt: skip
        if path == f"applications/{BOT_ID}/commands":
            self.commands = body
            return _json([])
        if parts[0] == "interactions":  # interactions/<id>/<token>/callback
            text = (body.get("data") or {}).get("content")
            if text is not None:
                self._replies[parts[2]].put_nowait(text)
            return _json({"interaction": {"id": parts[1], "type": 2}, "resource": {"type": body["type"]}})
        if parts[0] == "webhooks":  # webhooks/<app>/<token>
            self._replies[parts[2]].put_nowait(body["content"])
            return _json(self._message(body["content"]))
        if path == f"channels/{TEXT_CHANNEL_ID}/messages":
            self.messages.append(body["content"])
            return _json(self._message(body["content"]))
        return _json({"message": f"not implemented: {path}", "code": 0}, status=404)

    def _message(self, content: str) -> dict:
        return {"id": str(next(self._ids)), "channel_id": str(TEXT_CHANNEL_ID), "content": content,
                "author": self.bot.payload()["user"], "timestamp": "2026-01-01T00:00:00+00:00",
                "edited_timestamp": None, "tts": False, "mention_everyone": False, "mentions": [],
                "mention_roles": [], "attachments": [], "embeds": [], "pinned": False, "type": 0,
                "components": []}  # fmt: skip

    async def interaction(self, member: Member, name: str, options: dict) -> list[str]:
        """Answers are collected until the bot has been silent for a moment after the first one."""
        token = f"token-{next(self._ids)}"
        replies = self._replies[token] = asyncio.Queue()
        kinds = {str: 3, int: 4}
        data = {"id": "1", "name": name, "type": 1,
                "options": [{"name": k, "type": kinds[type(v)], "value": v} for k, v in options.items()]}  # fmt: skip
        channel = {"id": str(TEXT_CHANNEL_ID), "type": 0, "name": "general", "permissions": "0"}
        await self.dispatch("INTERACTION_CREATE", {
            "id": str(next(self._ids)), "application_id": str(BOT_ID), "type": 2, "token": token, "version": 1,
            "guild_id": str(GUILD_ID), "channel_id": str(TEXT_CHANNEL_ID), "channel": channel, "data": data,
            "member": member.payload() | {"permissions": "0"}, "locale": "en-US", "entitlements": [],
            "authorizing_integration_owners": {}, "context": 0, "attachment_size_limit": 0,
        })  # fmt: skip
        return [await asyncio.wait_for(replies.get(), 90)]

    # -- gateway -----------------------------------------------------------------------------------

    async def dispatch(self, event: str, data: dict) -> None:
        if self._gateway is not None:
            self._sequence += 1
            await self._gateway.send_json({"op": 0, "t": event, "s": self._sequence, "d": data})

    async def _serve_gateway(self, request: web.Request) -> web.WebSocketResponse:
        ws = self._gateway = web.WebSocketResponse()
        await ws.prepare(request)
        await ws.send_json({"op": 10, "d": {"heartbeat_interval": 40_000}})
        async for message in ws:
            data = json.loads(message.data)
            if data["op"] == 1:
                await asyncio.sleep(0.01)  # discord.py misjudges its latency if this is instant
                await ws.send_json({"op": 11})
            elif data["op"] == 2:
                await self.dispatch("READY", {
                    "v": 10, "user": self.bot.payload()["user"], "session_id": "main", "shard": [0, 1],
                    "resume_gateway_url": f"ws://127.0.0.1:{self.port}/gateway/",
                    "guilds": [{"id": str(GUILD_ID), "unavailable": True}],
                    "application": {"id": str(BOT_ID), "flags": 0},
                })  # fmt: skip
                await self.dispatch("GUILD_CREATE", self._guild())
            elif data["op"] == 4:
                await self._bot_voice_state(data["d"]["channel_id"])
        return ws

    def _guild(self) -> dict:
        def channel(channel_id: int, name: str, kind: int) -> dict:
            return {"id": str(channel_id), "name": name, "type": kind, "position": 0, "parent_id": None,
                    "permission_overwrites": [], "nsfw": False, "bitrate": 64000, "user_limit": 0}  # fmt: skip

        everyone = {"id": str(GUILD_ID), "name": "@everyone", "permissions": str(self.permissions), "position": 0,
                    "color": 0, "colors": {"primary_color": 0}, "hoist": False, "managed": False,
                    "mentionable": False, "flags": 0}  # fmt: skip
        return {"id": str(GUILD_ID), "name": "Test server", "owner_id": "1", "member_count": 2,
                "roles": [everyone], "emojis": [], "stickers": [], "features": [], "threads": [],
                "presences": [], "stage_instances": [], "guild_scheduled_events": [], "soundboard_sounds": [],
                "verification_level": 0, "default_message_notifications": 0, "explicit_content_filter": 0,
                "mfa_level": 0, "nsfw_level": 0, "premium_tier": 0, "system_channel_flags": 0,
                "preferred_locale": "en-US", "afk_timeout": 0, "premium_progress_bar_enabled": False,
                "channels": [channel(TEXT_CHANNEL_ID, "general", 0), channel(VOICE_CHANNEL_ID, "Lounge", 2),
                             channel(OTHER_VOICE_CHANNEL_ID, "Gaming", 2)],
                "members": [m.payload() for m in self.members.values()],
                "voice_states": [m.voice_state() for m in self.members.values() if m.channel_id]}  # fmt: skip

    async def _bot_voice_state(self, channel_id: str | None) -> None:
        was_connected = self.bot.channel_id is not None
        self.bot.channel_id = int(channel_id) if channel_id else None
        await self.dispatch("VOICE_STATE_UPDATE", self.bot.voice_state())
        if channel_id and not was_connected:
            await self.dispatch("VOICE_SERVER_UPDATE", {
                "token": "voice-token", "guild_id": str(GUILD_ID), "endpoint": f"127.0.0.1:{self.port}/voice",
            })  # fmt: skip

    async def kick_bot_from_voice(self) -> None:
        await self._bot_voice_state(None)
        if self._voice:
            await self._voice.close(code=4014)

    # -- voice gateway -----------------------------------------------------------------------------

    async def voice_send(self, message: dict) -> None:
        if self._voice is not None and not self._voice.closed:
            await self._voice.send_json(message)

    async def _voice_send_binary(self, op: int, data: bytes) -> None:
        self._voice_sequence += 1
        await self._voice.send_bytes(struct.pack(">HB", self._voice_sequence, op) + data)

    async def _serve_voice(self, request: web.Request) -> web.WebSocketResponse:
        ws = self._voice = web.WebSocketResponse()
        await ws.prepare(request)
        await ws.send_json({"op": 8, "d": {"heartbeat_interval": 10_000}})
        async for message in ws:
            if message.type is WSMsgType.BINARY:
                if message.data[0] == 26:
                    await self._bot_key_package(message.data[1:])
                continue
            data = json.loads(message.data)
            if data["op"] == 0:
                assert data["d"]["max_dave_protocol_version"] >= 1, "Discord refuses clients without DAVE"
                _, port = self._udp.get_extra_info("sockname")
                await ws.send_json(
                    {"op": 2, "d": {"ssrc": self.bot.ssrc, "ip": "127.0.0.1", "port": port, "modes": [MODE]}}
                )
            elif data["op"] == 1:
                await ws.send_json({"op": 4, "d": {
                    "mode": MODE, "secret_key": list(bytes(self._box)), "dave_protocol_version": 1,
                }})  # fmt: skip
            elif data["op"] == 3:
                await ws.send_json({"op": 6, "d": {"t": data["d"]["t"]}})
        self._voice = None
        self.voice_connected.clear()
        return ws

    async def _bot_key_package(self, key_package: bytes) -> None:
        """The bot wants into the encrypted group: the people already there let it in."""
        await self._voice_send_binary(25, self._sender.package)
        self._group = None
        for member in self.members.values():
            if member.channel_id == self.bot.channel_id and not member.bot:
                await self._admit(member)
        if self._group is not None:
            commit = self._commit(key_package)
            await self._voice_send_binary(30, struct.pack(">H", 0) + commit.welcome)
        ids = [str(m.id) for m in self.members.values() if m.channel_id == self.bot.channel_id and not m.bot]
        await self.voice_send({"op": 11, "d": {"user_ids": ids}})
        self.voice_connected.set()

    def _commit(self, key_package: bytes) -> davey.CommitWelcome:
        epoch = self._group.epoch or 0
        self._last_proposals = self._sender.add(key_package, epoch)
        commit = self._group.process_proposals(davey.ProposalsOperationType.append, self._last_proposals)
        for member in self.members.values():
            if member.dave and member.dave.ready and member.dave is not self._group:
                member.dave.process_proposals(davey.ProposalsOperationType.append, self._last_proposals)
            if member.dave and (member.dave is self._group or member.dave.ready):
                member.dave.process_commit(commit.commit)
        return commit

    async def _admit(self, member: Member) -> davey.CommitWelcome | None:
        member.dave = davey.DaveSession(1, member.id, VOICE_CHANNEL_ID)
        member.dave.set_external_sender(self._sender.package)
        key_package = member.dave.get_serialized_key_package()
        if self._group is None:
            self._group = member.dave
            return None
        joining, member.dave = member.dave, None
        commit = self._commit(key_package)
        joining.process_welcome(commit.welcome)
        member.dave = joining
        return commit

    async def voice_member_joined(self, member: Member) -> None:
        """Somebody joins a call the bot is already in; the bot has to follow the key change."""
        if self._voice is None or member.channel_id != self.bot.channel_id or member.bot:
            return
        await self.voice_send({"op": 11, "d": {"user_ids": [str(member.id)]}})
        commit = await self._admit(member)
        if commit is not None:
            self._transition += 1
            transition = struct.pack(">H", self._transition)
            await self._voice_send_binary(27, b"\x00" + self._last_proposals)
            await self._voice_send_binary(29, transition + commit.commit)
            await self.voice_send({"op": 22, "d": {"transition_id": self._transition}})

    # -- voice server ------------------------------------------------------------------------------

    def send_rtp(self, header: bytes, opus: bytes) -> None:
        if self._bot_address is None:
            return
        self._nonce += 1
        nonce = struct.pack("<I", self._nonce)
        level = b"\x10\x7f\x00\x00"  # body of the header extension, encrypted with the audio
        sealed = self._box.encrypt(level + opus, header, nonce + bytes(20)).ciphertext
        self._udp.sendto(header + sealed + nonce, self._bot_address)

    def received(self, data: bytes, address) -> None:
        self._bot_address = address
        if len(data) == 74 and data[:2] == b"\x00\x01":  # IP discovery
            ip = b"127.0.0.1".ljust(64, b"\0")
            self._udp.sendto(b"\x00\x02" + data[2:8] + ip + struct.pack(">H", address[1]), address)
            return
        if data[0] != 0x80:
            return  # keep-alive
        header, nonce = data[:12], data[-4:]
        opus = self._box.decrypt(data[12:-4], header, nonce + bytes(20))
        listener = next((m.dave for m in self.members.values() if m.dave and m.dave.ready), None)
        if listener is not None and opus != SILENCE:
            try:
                opus = listener.decrypt(BOT_ID, davey.MediaType.audio, opus)
            except Exception:
                self.dave_failures += 1
                return
        now = time.monotonic()
        if not self.recording:
            self.recording_started = now
        missing = int((now - self.recording_started) / 0.02) - len(self.recording) // FRAME
        if missing > 3:
            self.recording.extend(bytes(missing * FRAME))
        self.recording.extend(self._decoder.decode(bytes(opus)))

    def heard_since(self, moment: float) -> np.ndarray:
        """What the bot sent after `moment` (time.monotonic), as mono samples."""
        samples = np.frombuffer(bytes(self.recording), dtype=np.int16).reshape(-1, 2)[:, 0]
        return samples[max(0, int((moment - self.recording_started) * 48000)) :]


class _VoiceServer(asyncio.DatagramProtocol):
    def __init__(self, discord_server: FakeDiscord):
        self._server = discord_server

    def datagram_received(self, data, address):
        self._server.received(data, address)
