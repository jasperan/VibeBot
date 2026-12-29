"""The Discord client and its slash commands."""

import asyncio
import logging

import discord
from discord import app_commands
from discord.ext import commands
from discord.utils import escape_markdown

from vibebot.config import Settings
from vibebot.conversation import PERSONALITIES
from vibebot.errors import BackendError
from vibebot.music import MusicError
from vibebot.receive import VoiceClient
from vibebot.services import Services, is_healthy
from vibebot.session import Engines, Session

log = logging.getLogger(__name__)

PERMISSIONS = discord.Permissions(view_channel=True, send_messages=True, connect=True, speak=True)


class UserError(app_commands.AppCommandError):
    """The command cannot be done; the message tells the person why."""


class VibeBot(commands.Bot):
    def __init__(self, settings: Settings):
        # Only these two; neither needs to be switched on in the developer portal.
        intents = discord.Intents(guilds=True, voice_states=True)
        super().__init__(
            command_prefix=commands.when_mentioned,
            help_command=None,
            intents=intents,
            allowed_mentions=discord.AllowedMentions.none(),
        )
        self.settings = settings
        self.engines = Engines(settings)
        self.services = Services(settings.services)
        self.sessions: dict[int, Session] = {}
        self._background: set[asyncio.Task] = set()
        self._connecting: dict[int, asyncio.Lock] = {}

    async def setup_hook(self) -> None:
        await self.add_cog(Commands(self))
        await self.tree.sync()

    async def on_ready(self) -> None:
        log.info("Online as %s in %d server(s)", self.user, len(self.guilds))
        invite = discord.utils.oauth_url(
            self.user.id, permissions=PERMISSIONS, scopes=("bot", "applications.commands")
        )
        log.info("Invite it with %s", invite)

    async def on_voice_state_update(self, member: discord.Member, before, after) -> None:
        session = self.sessions.get(member.guild.id)
        if session is None:
            return
        if member.id == self.user.id and after.channel is None:
            # Kicked, or the channel was deleted. discord.py also passes through here while it reconnects.
            await asyncio.sleep(5)
            if self.sessions.get(member.guild.id) is session and not session.voice.is_connected():
                await self.end_session(member.guild.id)
        elif member.id == self.user.id and before.channel and before.channel != after.channel:
            session.moved()
            session.people_changed()
        else:
            session.people_changed()

    async def join(self, channel: discord.VoiceChannel | discord.StageChannel, text_channel) -> Session:
        """Connect to a voice channel, or move there."""
        guild_id = channel.guild.id
        allowed = channel.permissions_for(channel.guild.me)
        missing = [name for name in ("view_channel", "connect", "speak") if not getattr(allowed, name)]
        if missing:
            names = " and ".join(name.replace("_", " ").title() for name in missing)
            raise UserError(f"I need the permission {names} in {channel.mention}.")
        async with self._lock(guild_id):
            if session := self.sessions.get(guild_id):
                if session.voice.channel != channel:
                    await session.voice.move_to(channel)
                return session
            if channel.guild.voice_client:  # left over from a connection that failed
                await channel.guild.voice_client.disconnect(force=True)
            try:
                voice = await channel.connect(cls=VoiceClient, timeout=20)
            except TimeoutError:
                raise UserError("Discord's voice server did not answer. Try again in a moment.") from None
            session = self.sessions[guild_id] = Session(
                self.settings,
                self.engines,
                self.services,
                voice,
                send=text_channel.send,
                on_alone=lambda: self._keep(self.end_session(guild_id)),
            )
            return session

    def _keep(self, work) -> None:
        """Run in the background; asyncio alone would not keep the task alive."""
        task = asyncio.create_task(work)
        self._background.add(task)
        task.add_done_callback(self._background.discard)

    def _lock(self, guild_id: int) -> asyncio.Lock:
        """Joining and leaving one server happen one after the other."""
        return self._connecting.setdefault(guild_id, asyncio.Lock())

    async def end_session(self, guild_id: int) -> None:
        async with self._lock(guild_id):
            session = self.sessions.pop(guild_id, None)
            if session is None:
                return
            await session.close()
        if not self.sessions:
            await self.services.stop()

    async def close(self) -> None:
        await asyncio.gather(*(self.end_session(guild_id) for guild_id in list(self.sessions)))
        await self.services.stop()
        await self.engines.close()
        await super().close()


def _clock(seconds: int) -> str:
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}:{minutes:02d}:{seconds:02d}" if hours else f"{minutes}:{seconds:02d}"


def _voice_problem(state: discord.VoiceState | None) -> str:
    if state and state.deaf:
        return "**I am server-deafened, so I hear nothing until somebody changes that.** "
    if state and (state.mute or state.suppress):
        return "**I am not allowed to speak here, so nobody will hear me until somebody changes that.** "
    return ""


@app_commands.guild_only()
class Commands(commands.Cog):
    def __init__(self, bot: VibeBot):
        self.bot = bot

    async def cog_app_command_error(self, interaction: discord.Interaction, error: Exception) -> None:
        error = getattr(error, "original", error)
        if isinstance(error, (UserError, MusicError)):
            message = str(error)
        elif isinstance(error, discord.Forbidden):
            message = "Discord won't let me do that; my role lacks a permission here."
        else:
            log.error("/%s failed", interaction.command and interaction.command.name, exc_info=error)
            message = "Something went wrong; the details are in the bot's log."
        if interaction.response.is_done():
            await interaction.followup.send(message, ephemeral=True)
        else:
            await interaction.response.send_message(message, ephemeral=True)

    def _session(self, interaction: discord.Interaction) -> Session:
        """The session here, if the person asking is in the same voice channel."""
        session = self.bot.sessions.get(interaction.guild_id)
        if session is None:
            raise UserError("I'm not in a voice channel. Use /join, /listen or /play first.")
        state = interaction.user.voice
        if state is None or state.channel != session.voice.channel:
            raise UserError(f"Join {session.voice.channel.mention} to use that.")
        return session

    async def _join(self, interaction: discord.Interaction, move: bool = False) -> Session:
        """Like _session, but connects if needed. Only /join may pull the bot away from other people."""
        state = interaction.user.voice
        if state is None or state.channel is None:
            raise UserError("Join a voice channel first.")
        session = self.bot.sessions.get(interaction.guild_id)
        if session and session.voice.channel != state.channel and not move and session.people():
            raise UserError(f"I'm busy in {session.voice.channel.mention}. Use /join to call me over.")
        return await self.bot.join(state.channel, interaction.channel)

    # -- voice -------------------------------------------------------------------------------------

    @app_commands.command(description="Join your voice channel")
    async def join(self, interaction: discord.Interaction):
        await interaction.response.defer(ephemeral=True)
        session = await self._join(interaction, move=True)
        await interaction.followup.send(f"Joined {session.voice.channel.mention}.")

    @app_commands.command(description="Leave the voice channel and forget the conversation")
    async def leave(self, interaction: discord.Interaction):
        self._session(interaction)
        await interaction.response.defer(ephemeral=True)
        await self.bot.end_session(interaction.guild_id)
        await interaction.followup.send("Left.")

    @app_commands.command(description="Start or stop talking with everyone in your voice channel")
    async def listen(self, interaction: discord.Interaction):
        session = self.bot.sessions.get(interaction.guild_id)
        if session and session.listening:
            self._session(interaction).stop_listening()
            await interaction.response.send_message("Stopped listening. The conversation is forgotten.")
            return
        # Visible to the whole channel on purpose: people should know when they are being transcribed.
        await interaction.response.defer()
        session = await self._join(interaction)
        try:
            await session.listen()
        except BackendError as e:
            await interaction.followup.send(f"I can't listen yet: {e}")
            return
        name = self.bot.settings.voice.wake_words[0] if self.bot.settings.voice.wake_words else "my name"
        how = {
            "always": "Just talk.",
            "named": f"Say “{name}” to talk to me.",
            "auto": f"Just talk; when there are several of you, say “{name}” first.",
        }[self.bot.settings.voice.reply_when]
        problem = _voice_problem(session.voice.guild.me.voice)
        await interaction.followup.send(
            f"{problem}Listening in {session.voice.channel.mention}. {how} "
            "What you say is turned into text to answer you and is not saved. /listen again to stop."
        )

    @app_commands.command(description="Summarise the conversation so far")
    async def recap(self, interaction: discord.Interaction):
        session = self._session(interaction)
        if not len(session.history):
            raise UserError("Nothing has been said yet.")
        await interaction.response.defer(ephemeral=True)
        try:
            await interaction.followup.send((await session.recap())[:2000] or "I have nothing to add.")
        except BackendError as e:
            raise UserError(f"I can't summarise: {e}") from e

    @app_commands.command(description="Change how the bot talks")
    @app_commands.describe(preset="Who it should be")
    @app_commands.choices(preset=[app_commands.Choice(name=n, value=n) for n in ("default", *PERSONALITIES)])
    async def personality(self, interaction: discord.Interaction, preset: str):
        self._session(interaction).personality = preset
        await interaction.response.send_message(f"Personality: **{preset}**.")

    # -- music -------------------------------------------------------------------------------------

    @app_commands.command(description="Play a song from YouTube, or add it to the queue")
    @app_commands.describe(query="Song name or YouTube link")
    async def play(self, interaction: discord.Interaction, query: str):
        await interaction.response.defer()
        session = await self._join(interaction)
        song = await session.player.find(query)
        song.requester = interaction.user.display_name
        place = session.player.add(song)
        title = f"**{escape_markdown(song.title)}** [{_clock(song.duration)}]"
        await interaction.followup.send(f"Playing {title}" if place == 0 else f"Queued {title} (#{place})")

    @app_commands.command(description="Skip the current song")
    async def skip(self, interaction: discord.Interaction):
        song = self._session(interaction).player.skip()
        if song is None:
            raise UserError("Nothing is playing.")
        await interaction.response.send_message(f"Skipped **{escape_markdown(song.title)}**.")

    @app_commands.command(description="Show what is playing and what comes next")
    async def queue(self, interaction: discord.Interaction):
        session = self.bot.sessions.get(interaction.guild_id)
        if session is None or session.player.current is None:
            raise UserError("The queue is empty.")
        player = session.player
        lines = [f"**Now:** {escape_markdown(player.current.title[:120])}"]
        for i, song in enumerate(list(player.queue)[:10], 1):
            lines.append(f"{i}. {escape_markdown(song.title[:120])} [{_clock(song.duration)}]")
        if len(player.queue) > 10:
            lines.append(f"… and {len(player.queue) - 10} more")
        await interaction.response.send_message("\n".join(lines)[:2000], ephemeral=True)

    @app_commands.command(description="Pause the music")
    async def pause(self, interaction: discord.Interaction):
        if not self._session(interaction).player.pause():
            raise UserError("Nothing is playing.")
        await interaction.response.send_message("Paused.")

    @app_commands.command(description="Resume the music")
    async def resume(self, interaction: discord.Interaction):
        if not self._session(interaction).player.resume():
            raise UserError("Nothing is paused.")
        await interaction.response.send_message("Resumed.")

    @app_commands.command(description="Stop the music and clear the queue")
    async def stop(self, interaction: discord.Interaction):
        if not self._session(interaction).player.stop():
            raise UserError("Nothing is playing.")
        await interaction.response.send_message("Stopped, queue cleared.")

    @app_commands.command(description="Show the current song")
    async def np(self, interaction: discord.Interaction):
        session = self.bot.sessions.get(interaction.guild_id)
        if session is None or session.player.current is None:
            raise UserError("Nothing is playing.")
        player, song = session.player, session.player.current
        paused = ", paused" if player.paused else ""
        await interaction.response.send_message(
            f"**{escape_markdown(song.title)}** [{_clock(player.position)} / {_clock(song.duration)}{paused}], "
            f"asked for by {escape_markdown(song.requester)}\n<{song.page_url}>",
            ephemeral=True,
        )

    @app_commands.command(description="Set the music volume")
    @app_commands.describe(level="0 to 100")
    async def volume(self, interaction: discord.Interaction, level: app_commands.Range[int, 0, 100]):
        level = self._session(interaction).player.set_volume(level)
        await interaction.response.send_message(f"Volume {level}%.")

    # -- status ------------------------------------------------------------------------------------

    @app_commands.command(description="Show what the bot is doing and whether its models answer")
    async def status(self, interaction: discord.Interaction):
        await interaction.response.defer(ephemeral=True)
        bot, lines = self.bot, []
        session = bot.sessions.get(interaction.guild_id)
        if session is None:
            lines.append("Not in a voice channel here.")
        else:
            state = "listening" if session.listening else "not listening"
            lines.append(f"In {session.voice.channel.mention}, {state}, personality {session.personality}.")
            if session.last_timing:
                lines.append(f"Last answer took {session.last_timing}.")
            if session.sink.undecryptable:
                total = session.sink.undecryptable + session.sink.decrypted
                lines.append(
                    f"Voice frames that could not be decrypted: {session.sink.undecryptable} of {total}."
                )
        engines = {"Hears": bot.engines.asr, "Thinks": bot.engines.llm, "Speaks": bot.engines.tts}
        urls = {name: service.health_url for name, service in bot.services.config.items()}
        up, healthy = await asyncio.gather(
            asyncio.gather(*(engine.is_up() for engine in engines.values())),
            asyncio.gather(*(is_healthy(url) if url else asyncio.sleep(0) for url in urls.values())),
        )
        for (verb, engine), ok in zip(engines.items(), up, strict=True):
            lines.append(f"{verb} with {engine.name}{'' if ok else ': **not answering**'}")
        for name, ok in zip(urls, healthy, strict=True):
            process = bot.services.process(name)
            managed = f", pid {process.pid}" if process and process.poll() is None else ""
            word = "no health_url" if ok is None else "up" if ok else "down"
            lines.append(f"Service {name}: {word}{managed}")
        await interaction.followup.send("\n".join(lines)[:2000])
