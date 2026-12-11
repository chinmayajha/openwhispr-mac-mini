# Deployment & Multi-Device Setup Guide

## 1. Mac Mini Server Setup (Apple Silicon, 16 GB+ Unified Memory)

### Prerequisites
- macOS 14.2+ on Apple Silicon (M1/M2/M3/M4)
- `ffmpeg` compiled with `libopus` (`brew install ffmpeg`)
- `llama-server` (`brew install llama.cpp` or built from source into `~/openwhispr-server/bin/llama-server`)
- `uv` or Python 3.12+, plus `tailscale` (Homebrew or userspace `tailscaled`)

### Install Server & Models
```bash
mkdir -p ~/openwhispr-server/{models,logs,bin,deploy}
cp -r server ~/openwhispr-server/
cp -r deploy/* ~/openwhispr-server/deploy/
chmod +x ~/openwhispr-server/deploy/*.sh ~/openwhispr-server/deploy/ts

cd ~/openwhispr-server
uv venv .venv
.venv/bin/pip install -e ./server

# Download cleanup LLM (~774 MB) and winning summarizer LLM (~4.6 GiB)
curl -fL "https://huggingface.co/OpenWhispr/openwhispr-text-edit-0.8b-v1-GGUF/resolve/main/openwhispr-text-edit-0.8b-v1-Q8_0.gguf" \
  -o ~/openwhispr-server/models/openwhispr-text-edit-0.8b-v1-Q8_0.gguf

curl -fL "https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF/resolve/main/gemma-4-E4B-it-Q4_K_M.gguf" \
  -o ~/openwhispr-server/models/gemma-4-E4B-it-Q4_K_M.gguf
```
*(MLX ASR models `mlx-community/cohere-transcribe-2.0-6bit` and `mlx-community/Qwen3-ASR-1.7B-6bit` download automatically on first load.)*

### Configure Secrets & Single-Repo GitHub Deploy Key
```bash
mkdir -p ~/.config/openwhispr-server && chmod 700 ~/.config/openwhispr-server
cp deploy/secrets.env.example ~/.config/openwhispr-server/secrets.env
chmod 600 ~/.config/openwhispr-server/secrets.env

# Generate a single-repo SSH deploy key (add the .pub key with Write access to your PRIVATE vault repo)
ssh-keygen -t ed25519 -f ~/.config/openwhispr-server/vault_deploy_key -N "" -C "openwhispr-vault-sink"
cat ~/.config/openwhispr-server/vault_deploy_key.pub
```
Edit `~/.config/openwhispr-server/secrets.env` with a strong random `OPENWHISPR_API_KEY`, your Mac mini username, and your private GitHub vault SSH URL (`git@github.com:<user>/openwhispr-vault.git`).

### Install Reboot-Persistent LaunchAgents & Tailscale Funnel
```bash
for tpl in deploy/launchagents/*.plist.example; do
  name="$(basename "$tpl" .example)"
  sed "s|__USER__|$USER|g" "$tpl" > "$HOME/Library/LaunchAgents/$name"
  launchctl bootstrap "gui/$(id -u)" "$HOME/Library/LaunchAgents/$name"
done

# Authenticate Tailscale (disable key expiry in Tailscale Admin Console) and expose :8765 via Funnel:
~/openwhispr-server/deploy/ts up
~/openwhispr-server/deploy/ts funnel --bg 8765

# Verify all 4 services, Funnel URL, and exact vmmap Physical Footprint:
~/openwhispr-server/deploy/status.sh
```

---

## 2. MacBook Client Setup

### Save Client Credentials
```bash
mkdir -p ~/.config/openwhispr-client && chmod 700 ~/.config/openwhispr-client
cat > ~/.config/openwhispr-client/credentials.env <<'EOF'
OPENWHISPR_HTTPS_URL=https://<your-mac-mini>.ts.net
OPENWHISPR_API_KEY=<your-owk-api-key>
OPENWHISPR_VAULT_WEB_BASE=https://github.com/<your-username>/openwhispr-vault/blob/main
EOF
chmod 600 ~/.config/openwhispr-client/credentials.env
```

### OpenWhispr Desktop (`v1.12.5+`)
1. Install OpenWhispr (`brew install --cask openwhispr`).
2. Configure **Settings → Speech-to-Text → Dictation → Self-Hosted**:
   - **Server URL:** `https://<your-mac-mini>.ts.net/v1`
   - **Model:** `cohere-transcribe-2.0-6bit`
   - **Custom Header:** `Authorization` → `Bearer <API_KEY>`
3. Configure **Settings → AI Models → Dictation Cleanup → Self-Hosted**:
   - **Base URL:** `https://<your-mac-mini>.ts.net/v1`
   - **API Key:** `<API_KEY>`, **Model:** `openwhispr-text-edit-0.8b`
4. Configure **Settings → AI Models → Note Formatting** (and **Chat Intelligence**) → **Self-Hosted**:
   - **Base URL:** `https://<your-mac-mini>.ts.net/v1/summarizer/v1`
   - **API Key:** `<API_KEY>`, **Model:** `gemma-4-e4b-it-q4`
5. *(Optional automated setup on macOS)* Run `client/configure_openwhispr_mac.py 9229 gemma-4-e4b-it-q4` while OpenWhispr is temporarily launched with `--remote-debugging-port=9229` to wire all scopes, store keys in macOS Keychain, disable the built-in meeting detection popup, and run `testProviderConnection`.

### Install `ow-audio-tap`, `ow-meeting` CLI & `OWMeetingBar.app`
```bash
mkdir -p ~/.local/bin

# 1. Compile CoreAudio Process Tap helper (zero virtual drivers)
swiftc -O -framework AVFoundation -framework CoreAudio \
  client/mac_audio_tap.swift -o ~/.local/bin/ow-audio-tap

# 2. Link CLI tool
ln -sf "$(pwd)/client/ow_meeting.py" ~/.local/bin/ow-meeting
chmod +x ~/.local/bin/ow-meeting

# 3. Run Swift unit tests, build, ad-hoc sign, and install OWMeetingBar.app + LaunchAgent
./client/OWMeetingBar/build_and_install.sh
```
On first launch of `OWMeetingBar.app`, click its menu-bar waveform icon to grant **Input Monitoring** (for global double-tap Right Option `⌥⌥`) and macOS **System Audio Recording** when prompted.

---

## 3. Android (`Voice Keyboard`) & iOS

### Android
1. Install **[Voice Keyboard](https://github.com/rustemar/voice-keyboard)** from F-Droid or GitHub Releases.
2. **Speech recognition → Custom / OpenAI-compatible:**
   - **Endpoint URL:** `https://<your-mac-mini>.ts.net/v1/audio/transcriptions`
   - **API Key:** `<API_KEY>` · **Model:** `cohere-transcribe-2.0-6bit` · **Languages:** `en, hi`
3. **Post-processing (optional):**
   - **Endpoint URL:** `https://<your-mac-mini>.ts.net/v1/chat/completions`
   - **API Key:** `<API_KEY>` · **Model:** `openwhispr-text-edit-0.8b`

### iOS (OpenWhispr iOS BYOK)
Set Base URL `https://<your-mac-mini>.ts.net/v1`, Model `cohere-transcribe-2.0-6bit`, and `Authorization: Bearer <API_KEY>`.

---

## 4. Using the Summarizer & Meeting API From Any Machine

```bash
# Structured summary + extracted people[] + optional vault archival:
curl -fsS -H "Authorization: Bearer $OPENWHISPR_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"title":"Sync Notes","text":"Priya will deploy the fix Thursday 5 PM.","save_to_vault":true}' \
  "https://<your-mac-mini>.ts.net/v1/summaries"

# CLI helpers on macOS:
ow-meeting record "Design Sync"
ow-meeting upload ~/Downloads/call.m4a --title "Sprint Planning"
ow-meeting summarize ~/Downloads/raw-notes.txt --title "Architecture Sync" --save-vault
```

```python
from openai import OpenAI

client = OpenAI(
    base_url="https://<your-mac-mini>.ts.net/v1/summarizer/v1",
    api_key="<OPENWHISPR_API_KEY>",
)
resp = client.chat.completions.create(
    model="gemma-4-e4b-it-q4",
    messages=[{"role": "user", "content": "Summarize these notes and name every person mentioned..."}],
)
print(resp.choices[0].message.content)
```

---

## 5. Multi-Account Key Management (Segregated Vault Folders)

```bash
# Mint a new key writing to accounts/<name>/ (auto-restarts API):
~/openwhispr-server/deploy/add-account.sh <name>

# List / revoke keys:
~/openwhispr-server/deploy/add-account.sh --list
~/openwhispr-server/deploy/add-account.sh --remove <name>

# Swap default hot ASR model:
~/openwhispr-server/deploy/switch-model.sh cohere-transcribe-2.0-nano-6bit
```
