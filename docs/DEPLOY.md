# Deploying the live demo (Hugging Face Spaces)

The repo includes a `Dockerfile`, so the web interface can run as a free, public
**Hugging Face Space**. Visitors open a link and try the model in the browser.

## One-time setup

1. Create a free account at <https://huggingface.co>.
2. Click **New Space**. Choose:
   - Name: `semantic-text-compression`
   - SDK: **Docker** (blank template)
   - Hardware: **CPU basic (free)**
   - Visibility: Public
3. Clone the empty Space and copy this repository's files into it:

   ```bash
   git clone https://huggingface.co/spaces/<your-hf-username>/semantic-text-compression space
   cp -r app.py evaluate.py requirements.txt Dockerfile .dockerignore src static templates space/
   ```

4. Add this header at the very top of the Space's `README.md`:

   ```yaml
   ---
   title: Semantic Text Compression
   emoji: 🗜️
   colorFrom: blue
   colorTo: indigo
   sdk: docker
   app_port: 7860
   pinned: false
   ---
   ```

5. Commit and push. Hugging Face builds the image (about 5 to 10 minutes) and
   serves the app at `https://<your-hf-username>-semantic-text-compression.hf.space`.

6. Put that URL in this repo's README under **Live demo**.

## Run the container locally

```bash
docker build -t semantic-text-compression .
docker run --rm -p 7860:7860 semantic-text-compression
# open http://127.0.0.1:7860
```

## Notes

- The free tier sleeps after inactivity, so the first visit may take a minute to wake up.
- Input is capped at 5,000 characters per request (`MAX_CHARS` in `app.py`).
