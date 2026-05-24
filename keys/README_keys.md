# API Keys

Store your API keys in a file called `config.py` at the root of this project.
Copy `config_template.py` to `config.py` and fill in your credentials.

**NEVER commit `config.py` to Git.** It is listed in `.gitignore`.

| Key | Service | Where to get it |
|-----|---------|-----------------|
| `GOOGLE_STREETVIEW_KEY` | Google Maps Street View Static API | [Google Cloud Console](https://console.cloud.google.com/) |
| `OPENAI_KEY` | OpenAI Vision API (gpt-4o-mini) | [platform.openai.com](https://platform.openai.com/api-keys) |

## Cost Estimates
- **Street View**: ~$7 per 1 000 images (600×600)
- **OpenAI gpt-4o-mini**: ~$0.001–$0.003 per image annotation
