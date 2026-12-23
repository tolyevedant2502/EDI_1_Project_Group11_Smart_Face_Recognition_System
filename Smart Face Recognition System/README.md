# Smart and Privacy-Aware Face Recognition System — EDI-1 Group 11

A Streamlit application integrated from the original Group 11 repository (main commit 7e1dd70). The dashboard follows the provided dark reference layout, with live camera capture/upload, recognition output, measured image quality, anti-spoof result, XAI, history and quick actions. Values are real results, not illustrative scores.

## Run on your laptop

Use Python 3.12 (64-bit), an internet connection for first-time weights, and enough disk/RAM for TensorFlow, PyTorch and ArcFace. InsightFace may need a C++ compiler (Windows: Visual Studio C++ Build Tools; Linux: gcc/g++; macOS: Command Line Tools). Install OS prerequisites for OpenCV if required.

Open a terminal in the `Smart Face Recognition System` folder:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Windows: alternatively run `python Launch_EDI_Fixed.py`.
Visit http://localhost:8501 on the same computer. It is not a public URL.

## Demo flow

1. Settings → Load and verify all models. The first run downloads InsightFace buffalo_l and the two DeepFace FasNet checkpoint files. These checkpoints are not included in the ZIP.
2. Register Face: enter a consenting participant's name, grant both processing and enrollment consent, take a clear capture and click Register participant.
3. Recognize Face: capture/upload a photo with consent, click Analyze Capture.
4. Recognition attempts are automatically written to SQLite. Manage Profiles shows consented profiles; deletion removes their vectors and linked matched history.
5. Image Quality and Anti-Spoofing pages run their own checks without doing identity matching.
6. About Project includes the original research papers and presentation.

## Store data

`faces.db` is the local default; it was empty in the original repository. New tables are `profiles` and `recognition_history`. The old empty `embeddings` table is preserved in the included original file. Set `FACE_DB_PATH` to another local persistent SQLite file when needed. The app stores consent timestamp, participant ID, name, normalized 512-dimensional embedding, model ID, and attempt metadata, not the raw camera image. The session holds the last preview until cleared or closed. Keep the DB private; it contains biometric data, even though no raw facial images are stored.

## Shareable deployment (with durable data)

This is a Python app, not a static HTML page. Deploy the Dockerfile on a Python/container host with sufficient CPU and RAM for both models (start with several GB RAM; benchmark). Attach a persistent disk/volume mounted at `/data`, use a single app instance with SQLite, and enable HTTPS for camera capture.

Set these secrets on the host (not in GitHub):
- `APP_ACCESS_PASSWORD`: private group access password
- `APP_ADMIN_PASSWORD`: distinct administrator password
- `REQUIRE_LOGIN=1`
- `FACE_DB_PATH=/data/faces.db`

Do not publicly share the passwords or the database. Public hosting with real users requires stronger account-level authentication, privacy review, secure backups and retention policies. This is a limited college demonstration. The container expects the hosting provider to issue the URL and supply `PORT` (defaults to 8501). The Docker image has not been built on a hosted provider. Streamlit Community Cloud's app disk should not be relied on for persistent SQLite data.

## Tests

```bash
python -m unittest discover -s tests -v
```

- All 7 unit/integration tests passed in local Python. Test doubles were used for gate/decision/workflow tests; actual Haar detection executed on a blank image.
- Streamlit AppTest: all 9 navigation pages opened without exception; quick action navigation works.
- Real InsightFace buffalo_l and DeepFace FasNet checkpoints loaded successfully; an example image produced a 512-dimensional ArcFace embedding, FasNet result and quality result.
- End-to-end webcam capture and actual participant enrollment/match need testing on the user's own consented camera images. Model scores are not calibrated probabilities. Repository thresholds 0.50 / 0.35 / 0.05 were retained; calibrate on your own data.
- The original repository archive had no dataset/results folders; no dummy dataset or recognition history was added.

## Technical changes

- Empty app.py / registeration.py / requirements.txt implemented.
- Removed ArcFace's import-time sample-image execution and exit; model is lazy-loaded/cached. Both registration and recognition use buffalo_l consistently.
- Original face detection, image-quality algorithms and FasNet integrated into the shared pipeline.
- Replaced the import-time global SQLite connection with short-lived transactions and added consented profiles and history.
- Added quality and spoof gates, configurable recognition thresholds, missing/invalid image handling, explicit candidate/result semantics, storage/deletion and XAI.
- Browser camera capture replaces the desktop webcam loop in the web dashboard. Legacy standalone detection and quality scripts are retained.
- Dependencies and model licenses need review before use outside a non-commercial research demonstration.

Additional local checks: actual full registration-stage image pipeline returned READY and generated a real ArcFace embedding on a packaged example image (no enrollment or storage of the example); the launched Streamlit server returned a healthy HTTP response. This does not substitute for a participant webcam test.
