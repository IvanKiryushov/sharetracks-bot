import asyncio
import logging
import signal

import aiohttp
from aiohttp import web
from dotenv import load_dotenv

from .bot import COMMANDS, Commands, build_web
from .config import Config
from .db import DB
from .describe import Describer
from .feed import Feed
from .spotify import Spotify
from .telegram import Telegram, TelegramError


async def main() -> None:
    load_dotenv()
    cfg = Config.from_env()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    # Access logs would contain login codes from the callback address.
    logging.getLogger("aiohttp.access").setLevel(logging.WARNING)

    db = DB(cfg.db_path)
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=30)) as http:
        tg = Telegram(cfg.telegram_token, http)
        spotify = Spotify(cfg, db, http)
        feed = Feed(cfg, db, tg, spotify, Describer(cfg, http) if cfg.descriptions else None)
        commands = Commands(cfg, db, tg, spotify, feed)
        try:
            tg.username = (await tg.call("getMe"))["username"]
            await tg.call(
                "setMyCommands",
                commands=[{"command": c, "description": d} for c, d in COMMANDS.items()],
            )
        except TelegramError as e:
            raise SystemExit(f"Не удалось подключиться к Telegram. Проверьте токен в .env. {e}") from None

        runner = web.AppRunner(build_web(cfg, spotify, feed))
        await runner.setup()
        await web.TCPSite(runner, cfg.listen_host, cfg.listen_port).start()
        print(f"\nБот запущен. Откройте ссылку, чтобы войти: {commands.invite_link()}\n")
        try:
            async with asyncio.TaskGroup() as group:
                group.create_task(feed.run_forever())
                group.create_task(commands.run_forever())
        finally:
            await runner.cleanup()


if __name__ == "__main__":
    # docker stop sends SIGTERM: treat it like Ctrl+C for a clean exit.
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
