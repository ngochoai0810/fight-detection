"""Save local Telegram settings without printing credentials or sending messages."""
from getpass import getpass
from pathlib import Path
import re


def main():
    path = Path(__file__).resolve().parent.parent / '.env.telegram'
    if path.exists():
        if input('Replace existing Telegram settings? [y/N]: ').strip().lower() != 'y':
            return
    token = getpass('Bot token (hidden): ').strip()
    chat_id = input('Chat ID: ').strip()
    if not re.fullmatch(r'\d+:[A-Za-z0-9_-]+', token):
        raise SystemExit('Invalid bot token format. Settings were not saved.')
    if not re.fullmatch(r'-?\d+', chat_id):
        raise SystemExit('Chat ID must be a number. Settings were not saved.')
    path.write_text(f'TELEGRAM_BOT_TOKEN={token}\nTELEGRAM_CHAT_ID={chat_id}\n', encoding='utf-8')
    print('Saved .env.telegram locally. Restart dashboard and camera to enable alerts.')


if __name__ == '__main__':
    main()
