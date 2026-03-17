import 'dotenv/config';
import express from 'express';
import cors from 'cors';
import OpenAI from 'openai';

const app = express();
const PORT = process.env.PORT || 3000;

const openai = new OpenAI({
  apiKey: process.env.OPENAI_API_KEY,
});

app.use(cors({ origin: true }));
app.use(express.json({ limit: '64kb' }));

const EMOTION_SCHEMA = {
  type: 'json_schema',
  json_schema: {
    name: 'emotion_percentages',
    strict: true,
    schema: {
      type: 'object',
      properties: {
        angry: { type: 'number', description: 'Percentage 0-100 for angry' },
        doubt: { type: 'number', description: 'Percentage 0-100 for in doubt' },
        happy: { type: 'number', description: 'Percentage 0-100 for happy' },
        fear: { type: 'number', description: 'Percentage 0-100 for fear' },
        neutral: { type: 'number', description: 'Percentage 0-100 for neutral' },
        surprise: { type: 'number', description: 'Percentage 0-100 for surprise' },
      },
      required: ['angry', 'doubt', 'happy', 'fear', 'neutral', 'surprise'],
      additionalProperties: false,
    },
  },
};

app.post('/api/analyze', async (req, res) => {
  if (!process.env.OPENAI_API_KEY) {
    return res.status(500).json({ error: 'OPENAI_API_KEY is not set' });
  }

  const { blendshapes } = req.body;
  if (!blendshapes || typeof blendshapes !== 'object') {
    return res.status(400).json({ error: 'Request body must include blendshapes object' });
  }

  const blendshapesStr = JSON.stringify(blendshapes, null, 0);

  const prompt = `You are an expert at inferring emotion from facial expression data. Given the following face blendshape coefficients (each name maps to a score between 0 and 1), estimate the person's current emotional state as percentages for exactly these six emotions: neutral, happy, angry, in doubt, fear, surprise. The six percentages must sum to 100. Return only a JSON object with keys angry, doubt, happy, fear, neutral, surprise and number values.

Blendshapes (name: score):
${blendshapesStr}`;

  const systemContent =
    'You output only a JSON object with exactly six number keys: angry, doubt, happy, fear, neutral, surprise. Each value is 0-100. They must sum to 100. No other text. ' +
    'When inferring emotions from blendshapes: if mouthSmileLeft or mouthSmileRight is high, emotion is only happy. If jawOpen is high, emotion is only surprise. If browDownLeft or browDownRight is high, give more emphasis to angry. If mouthRight is high, only doubt is high.';

  try {
    let completion;
    try {
      completion = await openai.chat.completions.create({
        model: 'gpt-4o-mini',
        messages: [
          { role: 'system', content: systemContent },
          { role: 'user', content: prompt },
        ],
        response_format: EMOTION_SCHEMA,
      });
    } catch (schemaErr) {
      if (schemaErr?.code === 'invalid_request_error' || schemaErr?.status === 400) {
        completion = await openai.chat.completions.create({
          model: 'gpt-4o-mini',
          messages: [
            { role: 'system', content: systemContent },
            { role: 'user', content: prompt },
          ],
          response_format: { type: 'json_object' },
        });
      } else throw schemaErr;
    }

    let content = completion.choices[0]?.message?.content;
    if (!content || typeof content !== 'string') {
      return res.status(502).json({ error: 'Empty response from LLM' });
    }
    content = content.trim();
    const jsonMatch = content.match(/\{[\s\S]*\}/);
    if (jsonMatch) content = jsonMatch[0];

    const emotions = JSON.parse(content);
    if (
      typeof emotions.angry !== 'number' ||
      typeof emotions.doubt !== 'number' ||
      typeof emotions.happy !== 'number' ||
      typeof emotions.fear !== 'number' ||
      typeof emotions.neutral !== 'number' ||
      typeof emotions.surprise !== 'number'
    ) {
      return res.status(502).json({ error: 'LLM response missing required emotion fields' });
    }
    const sum = emotions.angry + emotions.doubt + emotions.happy + emotions.fear + emotions.neutral + emotions.surprise;
    if (Math.abs(sum - 100) > 1) {
      const scale = 100 / sum;
      emotions.angry = Math.round(emotions.angry * scale);
      emotions.doubt = Math.round(emotions.doubt * scale);
      emotions.happy = Math.round(emotions.happy * scale);
      emotions.fear = Math.round(emotions.fear * scale);
      emotions.neutral = Math.round(emotions.neutral * scale);
      emotions.surprise = Math.round(emotions.surprise * scale);
    }
    res.json(emotions);
  } catch (err) {
    console.error('OpenAI error:', err.message);
    res.status(err.status || 502).json({
      error: err.message || 'LLM request failed',
    });
  }
});

app.listen(PORT, () => {
  console.log(`Server running at http://localhost:${PORT}`);
});
