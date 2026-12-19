import fs from "node:fs";
import path from "node:path";
import { CharTokenizer } from "../src/llm/tokenizer.ts";
import {
  countParameters,
  estimateJsonSizeMB,
  TinyGPT,
} from "../src/llm/transformer.ts";
import { extractFeatures } from "../src/llm/features.ts";
import { NeuralIntentEncoder } from "../src/llm/encoder.ts";
import type { LossPoint } from "../src/llm/types.ts";

interface DatasetEntry {
  id: string;
  label: string;
  canonical: string;
  answer: string;
  examples: string[];
}

const DATASET_PATH = path.resolve("training_data/dataset.json");
const OUT_DIR = path.resolve("public/model");
const OUT_PATH = path.join(OUT_DIR, "yeobaek_model.json");

const MODEL_NAME = "여백 v2";
// Focused, fast, crisp GPT decoder trained completely from scratch on all canonical answers
const N_LAYER = 2;
const N_HEAD = 4;
const N_EMBD = 32;
const BLOCK_SIZE = 56;
const BATCH_SIZE = 6;
const MAX_STEPS = 2000;
const LEARNING_RATE = 0.016;
const MIN_LR = 0.0006;
const WEIGHT_DECAY = 0.001;
const WARMUP_STEPS = 70;
const EVAL_INTERVAL = 150;
const SEED = 42;

function buildEncoderVocabAndIdf(
  allTexts: string[]
): { vocab: string[]; idf: Float32Array } {
  const df = new Map<string, number>();
  for (const text of allTexts) {
    const feats = extractFeatures(text);
    for (const k of feats.keys()) {
      df.set(k, (df.get(k) ?? 0) + 1);
    }
  }
  const vocab = Array.from(df.keys()).sort();
  const N = allTexts.length;
  const idf = new Float32Array(vocab.length);
  for (let i = 0; i < vocab.length; i++) {
    const count = df.get(vocab[i]) ?? 1;
    idf[i] = Math.log((N + 1) / (count + 1)) + 1;
  }
  return { vocab, idf };
}

async function main() {
  const entries = JSON.parse(
    fs.readFileSync(DATASET_PATH, "utf-8")
  ) as DatasetEntry[];

  console.log("=== 여백 v2 From-Scratch Hybrid Training ===");
  console.log(`Intents: ${entries.length}`);

  // -------------------------------------------------------
  // Stage 1: Train NeuralIntentEncoder (Hangul Jamo + N-gram MLP)
  // -------------------------------------------------------
  const allSamples: Array<{ text: string; intentIndex: number }> = [];
  for (let i = 0; i < entries.length; i++) {
    const e = entries[i];
    const unique = new Set([e.canonical, ...e.examples]);
    for (const txt of unique) {
      allSamples.push({ text: txt, intentIndex: i });
    }
  }
  console.log(`Stage 1 samples: ${allSamples.length}`);

  // Evaluate held-out validation accuracy first (deterministic 85/15 split)
  const trainSplit: typeof allSamples = [];
  const valSplit: typeof allSamples = [];
  allSamples.forEach((s, idx) => {
    if (idx % 7 === 0) valSplit.push(s);
    else trainSplit.push(s);
  });

  const { vocab: valFeatVocab, idf: valIdf } = buildEncoderVocabAndIdf(
    trainSplit.map((s) => s.text)
  );
  const intentMeta = entries.map((e) => ({
    id: e.id,
    label: e.label,
    canonicalPrompt: `질문: ${e.canonical}\n답변: `,
  }));

  const evalEncoder = new NeuralIntentEncoder(valFeatVocab, valIdf, intentMeta, 40, 101);
  evalEncoder.train(trainSplit, {
    steps: 220,
    lr: 0.03,
    weightDecay: 0.012,
    featureDropout: 0.14,
    labelSmoothing: 0.03,
  });

  let valCorrect = 0;
  for (const s of valSplit) {
    const pred = evalEncoder.predict(s.text, 1)[0];
    if (pred && pred.index === s.intentIndex) valCorrect++;
  }
  const valAcc = valCorrect / Math.max(1, valSplit.length);
  console.log(
    `Encoder Validation Check: trainAcc=${(evalEncoder.trainAcc * 100).toFixed(1)}% | valAcc=${(valAcc * 100).toFixed(1)}% (${valCorrect}/${valSplit.length}) | loss=${evalEncoder.finalLoss.toFixed(4)}`
  );

  // Train final encoder on 100% of samples
  const { vocab: featVocab, idf: featIdf } = buildEncoderVocabAndIdf(
    allSamples.map((s) => s.text)
  );
  const finalEncoder = new NeuralIntentEncoder(featVocab, featIdf, intentMeta, 40, 42);
  finalEncoder.train(allSamples, {
    steps: 240,
    lr: 0.03,
    weightDecay: 0.012,
    featureDropout: 0.14,
    labelSmoothing: 0.03,
  });
  finalEncoder.valAcc = valAcc;
  console.log(
    `Final Encoder: features=${featVocab.length}, hidden=40, trainAcc=${(finalEncoder.trainAcc * 100).toFixed(1)}%, loss=${finalEncoder.finalLoss.toFixed(4)}`
  );

  // -------------------------------------------------------
  // Stage 2: Build clean canonical corpus & train TinyGPT Decoder from scratch
  // -------------------------------------------------------
  const corpusBlocks = entries.map(
    (e) => `질문: ${e.canonical}\n답변: ${e.answer}\n\n`
  );
  const rawText = corpusBlocks.join("");
  // Include lowercase ASCII + common Hangul jamo so normal user typing rarely drops chars
  const extraChars =
    "abcdefghijklmnopqrstuvwxyz0123456789ㄱㄴㄷㄹㅁㅂㅅㅇㅈㅊㅋㅌㅍㅎㅏㅐㅑㅓㅔㅕㅗㅛㅜㅠㅡㅣ!?.,~ ";
  const tokenizer = CharTokenizer.fromText(rawText + extraChars);
  const allIds = tokenizer.encode(rawText);

  const gptParams = countParameters({
    vocabSize: tokenizer.vocabSize,
    blockSize: BLOCK_SIZE,
    nLayer: N_LAYER,
    nEmbd: N_EMBD,
  });
  console.log("\n=== Stage 2: TinyGPT Decoder From-Scratch ===");
  console.log(`Corpus chars: ${rawText.length}`);
  console.log(`Vocab size:   ${tokenizer.vocabSize}`);
  console.log(`Config:       L=${N_LAYER}, H=${N_HEAD}, D=${N_EMBD}, T=${BLOCK_SIZE}`);
  console.log(`GPT Params:   ${gptParams.toLocaleString()} (est JSON ${estimateJsonSizeMB(gptParams).toFixed(2)} MB)`);

  // Collect exact start positions for every Q&A block
  const qaStarts: number[] = [];
  let cursor = 0;
  for (const blk of corpusBlocks) {
    qaStarts.push(cursor);
    cursor += blk.length;
  }
  const maxStart = Math.max(0, allIds.length - BLOCK_SIZE - 1);

  const model = new TinyGPT(
    {
      vocabSize: tokenizer.vocabSize,
      blockSize: BLOCK_SIZE,
      nLayer: N_LAYER,
      nHead: N_HEAD,
      nEmbd: N_EMBD,
    },
    tokenizer,
    SEED
  );

  let rng = 20261219;
  const rand = () => {
    rng = (rng + 0x6d2b79f5) | 0;
    let t = Math.imul(rng ^ (rng >>> 15), 1 | rng);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };

  const lossHistory: LossPoint[] = [];
  const startTime = Date.now();
  let emaLoss = 0;

  for (let step = 1; step <= MAX_STEPS; step++) {
    let lr = LEARNING_RATE;
    if (step <= WARMUP_STEPS) {
      lr = LEARNING_RATE * (step / WARMUP_STEPS);
    } else {
      const ratio = (step - WARMUP_STEPS) / Math.max(1, MAX_STEPS - WARMUP_STEPS);
      lr = MIN_LR + 0.5 * (1 + Math.cos(Math.PI * ratio)) * (LEARNING_RATE - MIN_LR);
    }

    model.zeroGrad();
    let batchLoss = 0;
    const lossScale = 1 / BATCH_SIZE;

    for (let b = 0; b < BATCH_SIZE; b++) {
      let start = 0;
      if (rand() < 0.35) {
        const s = qaStarts[Math.floor(rand() * qaStarts.length)];
        start = Math.min(s, maxStart);
      } else {
        start = Math.floor(rand() * Math.max(1, maxStart + 1));
      }
      const x = allIds.slice(start, start + BLOCK_SIZE);
      const y = allIds.slice(start + 1, start + BLOCK_SIZE + 1);
      batchLoss += model.forwardBackward(x, y, lossScale);
    }
    batchLoss /= BATCH_SIZE;
    emaLoss = step === 1 ? batchLoss : emaLoss * 0.92 + batchLoss * 0.08;
    model.adamStep(lr, WEIGHT_DECAY);

    if (step === 1 || step % EVAL_INTERVAL === 0 || step === MAX_STEPS) {
      const elapsed = ((Date.now() - startTime) / 1000).toFixed(1);
      lossHistory.push({
        step,
        trainLoss: Number(emaLoss.toFixed(4)),
      });
      console.log(
        `Step ${String(step).padStart(4)}/${MAX_STEPS} | loss ${batchLoss.toFixed(4)} | ema ${emaLoss.toFixed(4)} | lr ${lr.toFixed(5)} | ${elapsed}s`
      );
    }
  }
  model.lossHistory = lossHistory;

  // -------------------------------------------------------
  // Stage 3: End-to-End Verification on UNSEEN paraphrases & ALL canonical Q&As
  // -------------------------------------------------------
  console.log("\n=== End-to-End Unseen Paraphrase Test ===");
  const unseenTests = [
    "llm은 어떤 것인가",
    "엘엘엠에 대해 알려줘",
    "api 쓰나요?",
    "ㅇ",
    "ㅋㅋㅋ",
    "너 정체가 뭐임",
    "배고픈데 뭐 먹지",
    "공부하기 너무 싫다",
    "잠이 안오는데 어떡하지",
    "파이썬 처음 배우는데 팁좀",
    "오늘 너무 지치고 힘드네",
    "고맙습니다!",
  ];

  const decodeAnswer = (canonicalPrompt: string) => {
    const ctx = tokenizer.encode(canonicalPrompt);
    let out = "";
    for (let i = 0; i < 85; i++) {
      const { id } = model.sampleNextToken(ctx, {
        temperature: 0.1,
        topK: 1,
        topP: 1,
      });
      ctx.push(id);
      const ch = tokenizer.vocab[id] ?? "";
      out += ch;
      if (out.includes("\n")) {
        out = out.split("\n")[0];
        break;
      }
    }
    return out.trim();
  };

  for (const q of unseenTests) {
    const top = finalEncoder.predict(q, 1)[0];
    const reply = top ? decodeAnswer(top.canonicalPrompt) : "(no match)";
    console.log(
      `"${q}" -> [${top?.label} ${(top?.prob * 100).toFixed(0)}%] => ${reply}`
    );
  }

  let exactCount = 0;
  for (const e of entries) {
    const got = decodeAnswer(`질문: ${e.canonical}\n답변: `);
    if (got === e.answer) exactCount++;
  }
  console.log(`\nCanonical exact GPT decode match: ${exactCount}/${entries.length}`);

  // Save compact combined model bundle (Encoder + GPT Decoder)
  fs.mkdirSync(OUT_DIR, { recursive: true });
  const serialized = model.serialize(MODEL_NAME, "browser");
  serialized.lossHistory = lossHistory;
  serialized.finalLoss = lossHistory[lossHistory.length - 1]?.trainLoss ?? null;
  serialized.encoder = finalEncoder.serialize();

  fs.writeFileSync(OUT_PATH, JSON.stringify(serialized), "utf-8");
  const sizeMb = fs.statSync(OUT_PATH).size / (1024 * 1024);
  console.log(`Saved complete trained model to ${OUT_PATH} (${sizeMb.toFixed(2)} MB)`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
