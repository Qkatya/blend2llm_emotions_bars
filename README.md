# Blendshapes to Emotions

Web app that captures your webcam, runs MediaPipe Face Landmarker to extract blendshapes, sends them to an LLM, and displays emotion percentages (angry, sad, happy, fear) in a bar chart.

## Architecture

- **Frontend** (Vite): Webcam video, MediaPipe Face Landmarker with blendshapes, and a bar chart. Calls the backend every ~2.5s with the latest blendshapes.
- **Backend** (Node/Express): `POST /api/analyze` accepts `{ blendshapes }`, calls OpenAI with structured output, returns `{ angry, sad, happy, fear }` (percentages 0–100).

The OpenAI API key is only used on the server. Never commit it or expose it to the browser.

## Setup

**One-time:** set your OpenAI API key and install dependencies.

```bash
cd server
cp .env.example .env
# Edit .env and set OPENAI_API_KEY=your-key
npm install
cd ../frontend
npm install
cd ..
npm install
```

**Start both backend and frontend (one terminal):**

```bash
npm run dev
```

This starts the API at **http://localhost:3000** and the app at **http://localhost:5173** (or 5174, 5175 if 5173 is in use — check the terminal for the URL).

**Alternatively**, run in two terminals:

- Terminal 1: `cd server && npm run dev`
- Terminal 2: `cd frontend && npm run dev`

### Use the app

1. Open the app in your browser at the URL Vite prints (e.g. **http://localhost:5173** or **http://localhost:5175**). Do not open via `file://`.
2. Allow webcam access. You should see the video and blendshapes updating.
3. The emotion bar chart updates every few seconds once the API responds.

**If you see "NetworkError" or "Is the server running on port 3000?":**  
The backend must be running. Use `npm run dev` from the **project root** (so both server and frontend start), or run `cd server && npm run dev` in a separate terminal before opening the app.

## Security

- Store `OPENAI_API_KEY` in `server/.env` only. `.env` is gitignored.
- If the key was ever exposed (e.g. pasted in chat), rotate it in the [OpenAI dashboard](https://platform.openai.com/api-keys).

## Project layout

- `server/` – Express API, OpenAI integration, `.env.example`
- `frontend/` – Vite app, MediaPipe, Chart.js, single-page UI
