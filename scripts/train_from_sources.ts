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
import type { LossPoint, SerializedModel } from "../src/llm/types.ts";

interface DatasetEntry {
  id: string;
  label: string;
  canonical: string;
  answer: string;
  examples: string[];
}

interface ScannedFile {
  relPath: string;
  ext: string;
  sizeBytes: number;
  kind: "qa-json" | "qa-text" | "text" | "code";
  charCount: number;
  qaAdded: number;
}

interface CliConfig {
  sourcesDir: string;
  datasetPath: string;
  outPath: string;
  reportPath: string;
  modelName: string;
  gptSteps: number;
  encoderSteps: number;
  batchSize: number;
  blockSize: number;
  nLayer: number;
  nHead: number;
  nEmbd: number;
  lr: number;
  minLr: number;
  weightDecay: number;
  warmupSteps: number;
  evalInterval: number;
  seed: number;
  maxFileBytes: number;
  maxCorpusChars: number;
  resumeFrom: string | null;
  includeRepoCode: boolean;
}

const IGNORED_DIRS = new Set([
  "node_modules",
  ".git",
  "dist",
  "build",
  "coverage",
  ".next",
  ".turbo",
  ".cache",
  "__pycache__",
  ".venv",
  "venv",
  "target",
]);

const IGNORED_FILES = new Set([
  "package-lock.json",
  "bun.lock",
  "bun.lockb",
  "yarn.lock",
  "pnpm-lock.yaml",
  ".DS_Store",
  "GUIDE.md",
]);

const CODE_EXTENSIONS = new Set([
  ".ts",
  ".tsx",
  ".mts",
  ".cts",
  ".js",
  ".jsx",
  ".mjs",
  ".cjs",
  ".py",
  ".pyw",
  ".java",
  ".kt",
  ".kts",
  ".scala",
  ".c",
  ".h",
  ".cpp",
  ".cc",
  ".cxx",
  ".hpp",
  ".cs",
  ".go",
  ".rs",
  ".php",
  ".rb",
  ".swift",
  ".dart",
  ".lua",
  ".r",
  ".sql",
  ".sh",
  ".bash",
  ".zsh",
  ".ps1",
  ".bat",
  ".html",
  ".htm",
  ".css",
  ".scss",
  ".sass",
  ".less",
  ".vue",
  ".svelte",
  ".astro",
  ".xml",
  ".yaml",
  ".yml",
  ".toml",
  ".ini",
  ".cfg",
  ".conf",
  ".gradle",
  ".makefile",
  ".dockerfile",
]);

const TEXT_EXTENSIONS = new Set([
  ".txt",
  ".md",
  ".markdown",
  ".csv",
  ".tsv",
  ".json",
  ".jsonl",
  ".log",
  ".rst",
  ".tex",
]);

const BINARY_EXTENSIONS = new Set([
  ".png",
  ".jpg",
  ".jpeg",
  ".gif",
  ".webp",
  ".bmp",
  ".ico",
  ".svg",
  ".mp3",
  ".wav",
  ".ogg",
  ".mp4",
  ".mov",
  ".avi",
  ".webm",
  ".pdf",
  ".zip",
  ".tar",
  ".gz",
  ".7z",
  ".rar",
  ".woff",
  ".woff2",
  ".ttf",
  ".otf",
  ".eot",
  ".exe",
  ".dll",
  ".so",
  ".dylib",
  ".bin",
  ".wasm",
  ".sqlite",
  ".db",
  ".pyc",
]);

function parseNumber(val: string | undefined, fallback: number): number {
  if (!val) return fallback;
  const n = Number(val);
  return Number.isFinite(n) && n > 0 ? n : fallback;
}

function parseArgs(): CliConfig {
  const args = process.argv.slice(2);
  const map = new Map<string, string>();
  const flags = new Set<string>();

  for (let i = 0; i < args.length; i++) {
    const a = args[i];
    if (!a.startsWith("--")) continue;
    const eq = a.indexOf("=");
    if (eq !== -1) {
      map.set(a.slice(2, eq), a.slice(eq + 1));
    } else {
      const next = args[i + 1];
      if (next && !next.startsWith("--")) {
        map.set(a.slice(2), next);
        i++;
      } else {
        flags.add(a.slice(2));
      }
    }
  }

  const get = (cliKey: string, envKey?: string) =>
    map.get(cliKey) ?? (envKey ? process.env[envKey] : undefined);

  const outPath = path.resolve(
    get("out", "OUT_PATH") ?? "public/model/yeobaek_model.json"
  );
  const gptSteps = Math.round(
    parseNumber(get("gpt-steps", "GPT_STEPS"), 2500)
  );
  const warmupDefault = Math.max(20, Math.min(120, Math.round(gptSteps * 0.04)));
  const evalDefault = Math.max(25, Math.round(gptSteps / 16));
  const resumeEnv = get("resume", "RESUME_FROM_CHECKPOINT");
  const resumeFrom =
    flags.has("resume") || resumeEnv === "true" || resumeEnv === "1"
      ? outPath
      : resumeEnv && resumeEnv !== "false" && resumeEnv !== "0"
        ? path.resolve(resumeEnv)
        : null;

  const includeRepoFlag = get("include-repo-code", "INCLUDE_REPO_CODE");

  return {
    sourcesDir: path.resolve(get("sources-dir", "SOURCES_DIR") ?? "training_sources"),
    datasetPath: path.resolve(get("dataset", "DATASET_PATH") ?? "training_data/dataset.json"),
    outPath,
    reportPath: path.resolve(
      get("report", "REPORT_PATH") ??
        path.join(path.dirname(outPath), "training_report.json")
    ),
    modelName: get("name", "MODEL_NAME") ?? "여백 v2 (GitHub Auto-Trained)",
    gptSteps,
    encoderSteps: Math.round(
      parseNumber(get("encoder-steps", "ENCODER_STEPS"), 300)
    ),
    batchSize: Math.round(parseNumber(get("batch-size", "BATCH_SIZE"), 8)),
    blockSize: Math.round(parseNumber(get("block-size", "BLOCK_SIZE"), 56)),
    nLayer: Math.round(parseNumber(get("n-layer", "N_LAYER"), 2)),
    nHead: Math.round(parseNumber(get("n-head", "N_HEAD"), 4)),
    nEmbd: Math.round(parseNumber(get("n-embd", "N_EMBD"), 32)),
    lr: parseNumber(get("lr", "LEARNING_RATE"), 0.015),
    minLr: parseNumber(get("min-lr", "MIN_LR"), 0.0005),
    weightDecay: Number(get("weight-decay", "WEIGHT_DECAY") ?? 0.001),
    warmupSteps: Math.round(
      parseNumber(get("warmup-steps", "WARMUP_STEPS"), warmupDefault)
    ),
    evalInterval: Math.round(
      parseNumber(get("eval-interval", "EVAL_INTERVAL"), evalDefault)
    ),
    seed: Math.round(parseNumber(get("seed", "SEED"), 42)),
    maxFileBytes: Math.round(
      parseNumber(get("max-file-kb", "MAX_FILE_KB"), 2048) * 1024
    ),
    maxCorpusChars: Math.round(
      parseNumber(get("max-corpus-chars", "MAX_CORPUS_CHARS"), 400_000)
    ),
    resumeFrom,
    includeRepoCode:
      flags.has("include-repo-code") ||
      includeRepoFlag === "true" ||
      includeRepoFlag === "1",
  };
}

function isProbablyBinary(buf: Buffer): boolean {
  const sampleLen = Math.min(buf.length, 4096);
  let controlCount = 0;
  for (let i = 0; i < sampleLen; i++) {
    const b = buf[i];
    if (b === 0) return true;
    // Allow \t (9), \n (10), \r (13)
    if (b < 32 && b !== 9 && b !== 10 && b !== 13) {
      controlCount++;
    }
  }
  return sampleLen > 0 && controlCount / sampleLen > 0.1;
}

function walkFiles(dir: string, rootDir: string, out: string[] = []): string[] {
  if (!fs.existsSync(dir)) return out;
  const entries = fs.readdirSync(dir, { withFileTypes: true });
  for (const entry of entries) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      if (IGNORED_DIRS.has(entry.name)) continue;
      // Avoid ingesting the generated model output back into training data
      const rel = path.relative(rootDir, full).replaceAll("\\", "/");
      if (rel === "public/model" || rel.startsWith("public/model/")) continue;
      walkFiles(full, rootDir, out);
    } else if (entry.isFile()) {
      if (IGNORED_FILES.has(entry.name)) continue;
      out.push(full);
    }
  }
  return out;
}

function slugify(s: string): string {
  return s
    .toLowerCase()
    .replace(/[^a-z0-9가-힣]+/g, "_")
    .replace(/^_+|_+$/g, "")
    .slice(0, 40);
}

/**
 * Extracts structured Q&A entries from flexible JSON formats:
 * - DatasetEntry[] ({ id, label, canonical, answer, examples })
 * - Array<{ q, a }> / Array<{ question, answer }> / Array<{ prompt, response }>
 */
function tryParseQaJson(
  raw: string,
  relPath: string
): DatasetEntry[] | null {
  try {
    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed) || parsed.length === 0) return null;

    const results: DatasetEntry[] = [];
    for (let i = 0; i < parsed.length; i++) {
      const item = parsed[i];
      if (!item || typeof item !== "object") continue;

      const rec = item as Record<string, unknown>;
      if (
        typeof rec.canonical === "string" &&
        typeof rec.answer === "string"
      ) {
        const examples = Array.isArray(rec.examples)
          ? rec.examples.filter((x): x is string => typeof x === "string" && x.trim().length > 0)
          : [rec.canonical];
        results.push({
          id:
            typeof rec.id === "string" && rec.id.trim()
              ? rec.id.trim()
              : `${slugify(relPath)}_${i + 1}`,
          label:
            typeof rec.label === "string" && rec.label.trim()
              ? rec.label.trim()
              : rec.canonical.slice(0, 16),
          canonical: rec.canonical.trim(),
          answer: rec.answer.trim(),
          examples,
        });
        continue;
      }

      const q =
        typeof rec.q === "string"
          ? rec.q
          : typeof rec.question === "string"
            ? rec.question
            : typeof rec.prompt === "string"
              ? rec.prompt
              : null;
      const a =
        typeof rec.a === "string"
          ? rec.a
          : typeof rec.answer === "string"
            ? rec.answer
            : typeof rec.response === "string"
              ? rec.response
              : null;

      if (q && a && q.trim() && a.trim()) {
        const examples = Array.isArray(rec.examples)
          ? rec.examples.filter((x): x is string => typeof x === "string" && x.trim().length > 0)
          : [q.trim()];
        results.push({
          id: `${slugify(relPath)}_${i + 1}`,
          label:
            typeof rec.label === "string" && rec.label.trim()
              ? rec.label.trim()
              : q.trim().slice(0, 16),
          canonical: q.trim(),
          answer: a.trim(),
          examples,
        });
      }
    }
    return results.length > 0 ? results : null;
  } catch {
    return null;
  }
}

/**
 * Extracts "질문: ... / 답변: ..." or "Q: ... / A: ..." blocks from .txt / .md files.
 */
function tryParseQaText(raw: string, relPath: string): DatasetEntry[] {
  const results: DatasetEntry[] = [];
  const regex =
    /(?:^|\n)(?:질문|Q)\s*[:：]\s*(.+?)\r?\n(?:답변|A)\s*[:：]\s*(.+?)(?=\r?\n(?:질문|Q)\s*[:：]|\r?\n\s*\r?\n|$)/gs;
  let match: RegExpExecArray | null;
  let idx = 0;
  while ((match = regex.exec(raw)) !== null) {
    const q = match[1].trim();
    const a = match[2].replace(/\r?\n/g, " ").trim();
    if (!q || !a) continue;
    idx++;
    results.push({
      id: `${slugify(relPath)}_qa_${idx}`,
      label: q.slice(0, 16),
      canonical: q,
      answer: a,
      examples: [q],
    });
  }
  return results;
}

function normalizeTextContent(raw: string): string {
  return raw
    .replace(/^\uFEFF/, "")
    .replace(/\r\n/g, "\n")
    .replace(/\r/g, "\n")
    .replace(/\n{4,}/g, "\n\n\n")
    .trim();
}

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

function mergeEntries(base: DatasetEntry[], extra: DatasetEntry[]): DatasetEntry[] {
  const byId = new Map<string, DatasetEntry>();
  const byCanonical = new Map<string, DatasetEntry>();

  for (const entry of base) {
    const copy: DatasetEntry = {
      ...entry,
      examples: [...new Set([entry.canonical, ...entry.examples])],
    };
    byId.set(copy.id, copy);
    byCanonical.set(copy.canonical.trim(), copy);
  }

  for (const e of extra) {
    const existing = byId.get(e.id) ?? byCanonical.get(e.canonical.trim());
    if (existing) {
      const merged = new Set([...existing.examples, e.canonical, ...e.examples]);
      existing.examples = Array.from(merged);
      if (e.answer && e.answer.trim()) existing.answer = e.answer.trim();
    } else {
      const copy: DatasetEntry = {
        ...e,
        examples: [...new Set([e.canonical, ...e.examples])],
      };
      byId.set(copy.id, copy);
      byCanonical.set(copy.canonical.trim(), copy);
    }
  }

  return Array.from(byId.values());
}

async function main() {
  const cfg = parseArgs();
  const repoRoot = process.cwd();

  console.log("=== 여백 자동 학습 파이프라인 (From-Scratch) ===");
  console.log(`Sources dir:   ${cfg.sourcesDir}`);
  console.log(`Base dataset:  ${cfg.datasetPath}`);
  console.log(`Output model:  ${cfg.outPath}`);
  console.log(`GPT steps:     ${cfg.gptSteps} | Encoder steps: ${cfg.encoderSteps}`);
  console.log(`Include repo:  ${cfg.includeRepoCode ? "yes" : "no"}`);

  // 1. Load base structured dataset
  const baseEntries: DatasetEntry[] = fs.existsSync(cfg.datasetPath)
    ? (JSON.parse(fs.readFileSync(cfg.datasetPath, "utf-8")) as DatasetEntry[])
    : [];

  // 2. Recursively scan all txt / code / data files in training_sources (and optionally repo code)
  const candidateFiles = new Set<string>();
  for (const f of walkFiles(cfg.sourcesDir, repoRoot)) {
    candidateFiles.add(f);
  }
  if (cfg.includeRepoCode) {
    for (const f of walkFiles(repoRoot, repoRoot)) {
      candidateFiles.add(f);
    }
  }

  const sortedFiles = Array.from(candidateFiles).sort();
  const scanned: ScannedFile[] = [];
  const extraQaEntries: DatasetEntry[] = [];
  const rawCorpusChunks: Array<{ header: string; text: string; isCode: boolean }> = [];
  const skippedReasons: string[] = [];

  for (const fullPath of sortedFiles) {
    const relPath = path.relative(repoRoot, fullPath).replaceAll("\\", "/");
    const ext = path.extname(fullPath).toLowerCase();

    if (BINARY_EXTENSIONS.has(ext)) {
      skippedReasons.push(`${relPath} (binary ext)`);
      continue;
    }

    const stat = fs.statSync(fullPath);
    if (stat.size === 0 || stat.size > cfg.maxFileBytes) {
      skippedReasons.push(`${relPath} (size=${stat.size})`);
      continue;
    }

    const buf = fs.readFileSync(fullPath);
    if (isProbablyBinary(buf)) {
      skippedReasons.push(`${relPath} (binary bytes)`);
      continue;
    }

    const content = normalizeTextContent(buf.toString("utf-8"));
    if (!content) continue;

    // Avoid duplicating the base dataset JSON file if includeRepoCode is on
    if (path.resolve(fullPath) === cfg.datasetPath) continue;

    if (ext === ".json") {
      const qa = tryParseQaJson(content, relPath);
      if (qa) {
        extraQaEntries.push(...qa);
        scanned.push({
          relPath,
          ext: ext || "(no-ext)",
          sizeBytes: stat.size,
          kind: "qa-json",
          charCount: content.length,
          qaAdded: qa.length,
        });
        continue;
      }
    }

    if (ext === ".txt" || ext === ".md" || ext === ".markdown") {
      const qa = tryParseQaText(content, relPath);
      if (qa.length > 0) {
        extraQaEntries.push(...qa);
        scanned.push({
          relPath,
          ext: ext || "(no-ext)",
          sizeBytes: stat.size,
          kind: "qa-text",
          charCount: content.length,
          qaAdded: qa.length,
        });
        continue;
      }
    }

    const isCode =
      CODE_EXTENSIONS.has(ext) ||
      (!TEXT_EXTENSIONS.has(ext) &&
        (content.includes("function ") ||
          content.includes("def ") ||
          content.includes("import ") ||
          content.includes("class ")));

    rawCorpusChunks.push({
      header: `[파일: ${relPath}]\n`,
      text: content,
      isCode,
    });
    scanned.push({
      relPath,
      ext: ext || "(no-ext)",
      sizeBytes: stat.size,
      kind: isCode ? "code" : "text",
      charCount: content.length,
      qaAdded: 0,
    });
  }

  const allEntries = mergeEntries(baseEntries, extraQaEntries);
  console.log(`\nScanned files: ${scanned.length} ingested, ${skippedReasons.length} skipped`);
  for (const s of scanned.slice(0, 30)) {
    console.log(
      `  - [${s.kind.padEnd(7)}] ${s.relPath} (${s.charCount.toLocaleString()} chars${s.qaAdded ? `, +${s.qaAdded} Q&A` : ""})`
    );
  }
  if (scanned.length > 30) {
    console.log(`  ... and ${scanned.length - 30} more files`);
  }

  // -------------------------------------------------------
  // Stage 1: Train NeuralIntentEncoder (Hangul Jamo + N-gram MLP)
  // -------------------------------------------------------
  const allSamples: Array<{ text: string; intentIndex: number }> = [];
  for (let i = 0; i < allEntries.length; i++) {
    const e = allEntries[i];
    const unique = new Set([e.canonical, ...e.examples]);
    for (const txt of unique) {
      allSamples.push({ text: txt, intentIndex: i });
    }
  }

  const intentMeta = allEntries.map((e) => ({
    id: e.id,
    label: e.label,
    canonicalPrompt: `질문: ${e.canonical}\n답변: `,
  }));

  console.log(`\n=== Stage 1: NeuralIntentEncoder (${allEntries.length} intents, ${allSamples.length} samples) ===`);

  const trainSplit: typeof allSamples = [];
  const valSplit: typeof allSamples = [];
  allSamples.forEach((s, idx) => {
    if (idx % 7 === 0) valSplit.push(s);
    else trainSplit.push(s);
  });

  const { vocab: valFeatVocab, idf: valIdf } = buildEncoderVocabAndIdf(
    trainSplit.map((s) => s.text)
  );
  const evalHidden = Math.min(64, Math.max(44, Math.ceil(allEntries.length * 0.9)));
  const evalEncoder = new NeuralIntentEncoder(
    valFeatVocab,
    valIdf,
    intentMeta,
    evalHidden,
    101
  );
  evalEncoder.train(trainSplit, {
    steps: Math.max(100, cfg.encoderSteps - 20),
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
    `Validation: trainAcc=${(evalEncoder.trainAcc * 100).toFixed(1)}% | valAcc=${(valAcc * 100).toFixed(1)}% (${valCorrect}/${valSplit.length}) | loss=${evalEncoder.finalLoss.toFixed(4)}`
  );

  const { vocab: featVocab, idf: featIdf } = buildEncoderVocabAndIdf(
    allSamples.map((s) => s.text)
  );
  const finalEncoder = new NeuralIntentEncoder(
    featVocab,
    featIdf,
    intentMeta,
    evalHidden,
    cfg.seed
  );
  finalEncoder.train(allSamples, {
    steps: cfg.encoderSteps,
    lr: 0.03,
    weightDecay: 0.012,
    featureDropout: 0.14,
    labelSmoothing: 0.03,
  });
  finalEncoder.valAcc = valAcc;
  console.log(
    `Final Encoder: features=${featVocab.length}, hidden=${evalHidden}, steps=${cfg.encoderSteps}, trainAcc=${(finalEncoder.trainAcc * 100).toFixed(1)}%, loss=${finalEncoder.finalLoss.toFixed(4)}`
  );

  // -------------------------------------------------------
  // Stage 2: Combine canonical Q&As + ALL scanned txt/code files
  // -------------------------------------------------------
  const qaBlocks = allEntries.map(
    (e) => `질문: ${e.canonical}\n답변: ${e.answer}\n\n`
  );
  const qaCorpus = qaBlocks.join("");

  let sourceCorpus = "";
  const sourceStarts: number[] = [];
  let sourceBudget = Math.max(0, cfg.maxCorpusChars - qaCorpus.length);
  for (const chunk of rawCorpusChunks) {
    if (sourceBudget <= 0) break;
    const block = `${chunk.header}${chunk.text}\n\n`;
    const clipped =
      block.length > sourceBudget ? block.slice(0, sourceBudget) : block;
    sourceStarts.push(qaCorpus.length + sourceCorpus.length);
    sourceCorpus += clipped;
    sourceBudget -= clipped.length;
  }

  const fullText = qaCorpus + sourceCorpus;
  const extraChars =
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789ㄱㄴㄷㄹㅁㅂㅅㅇㅈㅊㅋㅌㅍㅎㅏㅐㅑㅓㅔㅕㅗㅛㅜㅠㅡㅣ!?.,~:;()[]{}+-*/=<>&|_'\"`#@$%^\\ \n\t";

  // Resume support if checkpoint exists and matches architecture/vocab
  let model: TinyGPT | null = null;
  let tokenizer: CharTokenizer;
  let lossHistory: LossPoint[] = [];
  let startStep = 0;

  if (cfg.resumeFrom && fs.existsSync(cfg.resumeFrom)) {
    try {
      const existing = JSON.parse(
        fs.readFileSync(cfg.resumeFrom, "utf-8")
      ) as SerializedModel;
      const candidateTok = new CharTokenizer(existing.vocab);
      const allPresent = [...fullText].every((ch) =>
        candidateTok.stoi.has(ch)
      );
      if (
        allPresent &&
        existing.config.nLayer === cfg.nLayer &&
        existing.config.nHead === cfg.nHead &&
        existing.config.nEmbd === cfg.nEmbd &&
        existing.config.blockSize === cfg.blockSize
      ) {
        model = TinyGPT.deserialize(existing);
        tokenizer = candidateTok;
        lossHistory = existing.lossHistory ?? [];
        startStep = existing.step ?? 0;
        console.log(`\nResuming TinyGPT from ${cfg.resumeFrom} (step ${startStep})`);
      } else {
        console.log("\nCheckpoint vocab/config differs from new corpus — training TinyGPT from scratch.");
      }
    } catch {
      console.log("\nCould not load checkpoint — training TinyGPT from scratch.");
    }
  }

  if (!model) {
    tokenizer = CharTokenizer.fromText(fullText + extraChars);
    model = new TinyGPT(
      {
        vocabSize: tokenizer.vocabSize,
        blockSize: cfg.blockSize,
        nLayer: cfg.nLayer,
        nHead: cfg.nHead,
        nEmbd: cfg.nEmbd,
      },
      tokenizer,
      cfg.seed
    );
  } else {
    tokenizer = model.tokenizer;
  }

  const allIds = tokenizer.encode(fullText);
  const qaEndOffset = qaCorpus.length;
  const maxStart = Math.max(0, allIds.length - cfg.blockSize - 1);

  const qaStarts: number[] = [];
  let cursor = 0;
  for (const blk of qaBlocks) {
    qaStarts.push(cursor);
    cursor += blk.length;
  }
  const qaMaxStart = Math.max(0, qaEndOffset - cfg.blockSize - 1);

  const gptParams = countParameters({
    vocabSize: tokenizer.vocabSize,
    blockSize: cfg.blockSize,
    nLayer: cfg.nLayer,
    nEmbd: cfg.nEmbd,
  });

  console.log("\n=== Stage 2: TinyGPT Decoder ===");
  console.log(`Total corpus: ${fullText.length.toLocaleString()} chars (Q&A ${qaCorpus.length.toLocaleString()} + Files ${sourceCorpus.length.toLocaleString()})`);
  console.log(`Vocab size:   ${tokenizer.vocabSize}`);
  console.log(`Config:       L=${cfg.nLayer}, H=${cfg.nHead}, D=${cfg.nEmbd}, T=${cfg.blockSize}, batch=${cfg.batchSize}`);
  console.log(`GPT Params:   ${gptParams.toLocaleString()} (est JSON ${estimateJsonSizeMB(gptParams).toFixed(2)} MB)`);

  let rng = 20261219 + cfg.seed;
  const rand = () => {
    rng = (rng + 0x6d2b79f5) | 0;
    let t = Math.imul(rng ^ (rng >>> 15), 1 | rng);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };

  const hasSources = sourceCorpus.length > cfg.blockSize + 2;
  const startTime = Date.now();
  let emaLoss = lossHistory.length > 0 ? lossHistory[lossHistory.length - 1].trainLoss : 0;

  for (let i = 1; i <= cfg.gptSteps; i++) {
    const step = startStep + i;
    let lr = cfg.lr;
    if (i <= cfg.warmupSteps) {
      lr = cfg.lr * (i / cfg.warmupSteps);
    } else {
      const ratio = (i - cfg.warmupSteps) / Math.max(1, cfg.gptSteps - cfg.warmupSteps);
      lr = cfg.minLr + 0.5 * (1 + Math.cos(Math.PI * ratio)) * (cfg.lr - cfg.minLr);
    }

    model.zeroGrad();
    let batchLoss = 0;
    const lossScale = 1 / cfg.batchSize;

    for (let b = 0; b < cfg.batchSize; b++) {
      let start = 0;
      const p = rand();
      if (!hasSources) {
        if (p < 0.35 && qaStarts.length > 0) {
          start = Math.min(qaStarts[Math.floor(rand() * qaStarts.length)], maxStart);
        } else {
          start = Math.floor(rand() * Math.max(1, maxStart + 1));
        }
      } else {
        // Balanced mixture: keep Q&A answers rock-solid while thoroughly learning all files
        if (p < 0.25 && qaStarts.length > 0) {
          start = Math.min(qaStarts[Math.floor(rand() * qaStarts.length)], maxStart);
        } else if (p < 0.55 && qaMaxStart > 0) {
          start = Math.floor(rand() * (qaMaxStart + 1));
        } else if (p < 0.7 && sourceStarts.length > 0) {
          start = Math.min(sourceStarts[Math.floor(rand() * sourceStarts.length)], maxStart);
        } else {
          start = Math.floor(rand() * Math.max(1, maxStart + 1));
        }
      }

      const x = allIds.slice(start, start + cfg.blockSize);
      const y = allIds.slice(start + 1, start + cfg.blockSize + 1);
      batchLoss += model.forwardBackward(x, y, lossScale);
    }

    batchLoss /= cfg.batchSize;
    emaLoss = i === 1 && emaLoss === 0 ? batchLoss : emaLoss * 0.92 + batchLoss * 0.08;
    model.adamStep(lr, cfg.weightDecay);

    if (i === 1 || i % cfg.evalInterval === 0 || i === cfg.gptSteps) {
      const elapsed = ((Date.now() - startTime) / 1000).toFixed(1);
      lossHistory.push({
        step,
        trainLoss: Number(emaLoss.toFixed(4)),
      });
      console.log(
        `Step ${String(i).padStart(4)}/${cfg.gptSteps} (total ${step}) | loss ${batchLoss.toFixed(4)} | ema ${emaLoss.toFixed(4)} | lr ${lr.toFixed(5)} | ${elapsed}s`
      );
    }
  }

  model.lossHistory = lossHistory.slice(-80);
  model.step = startStep + cfg.gptSteps;

  // -------------------------------------------------------
  // Stage 3: Save model & training report
  // -------------------------------------------------------
  fs.mkdirSync(path.dirname(cfg.outPath), { recursive: true });
  const serialized = model.serialize(cfg.modelName, "browser");
  serialized.step = model.step;
  serialized.lossHistory = model.lossHistory;
  serialized.finalLoss = model.lossHistory[model.lossHistory.length - 1]?.trainLoss ?? null;
  serialized.encoder = finalEncoder.serialize();

  fs.writeFileSync(cfg.outPath, JSON.stringify(serialized), "utf-8");
  const sizeMb = fs.statSync(cfg.outPath).size / (1024 * 1024);

  const report = {
    trainedAt: new Date().toISOString(),
    modelName: cfg.modelName,
    outputPath: path.relative(repoRoot, cfg.outPath).replaceAll("\\", "/"),
    modelSizeMB: Number(sizeMb.toFixed(2)),
    config: serialized.config,
    gptParams,
    gptStepsThisRun: cfg.gptSteps,
    gptTotalSteps: model.step,
    gptFinalLoss: serialized.finalLoss,
    encoder: {
      intents: allEntries.length,
      samples: allSamples.length,
      features: featVocab.length,
      hiddenDim: evalHidden,
      steps: cfg.encoderSteps,
      trainAcc: Number(finalEncoder.trainAcc.toFixed(4)),
      valAcc: Number(valAcc.toFixed(4)),
      finalLoss: Number(finalEncoder.finalLoss.toFixed(4)),
    },
    corpus: {
      qaChars: qaCorpus.length,
      sourceChars: sourceCorpus.length,
      totalChars: fullText.length,
      filesIngested: scanned.length,
      filesSkipped: skippedReasons.length,
      extraQaEntries: extraQaEntries.length,
      files: scanned,
    },
    elapsedSeconds: Number(((Date.now() - startTime) / 1000).toFixed(1)),
  };

  fs.mkdirSync(path.dirname(cfg.reportPath), { recursive: true });
  fs.writeFileSync(cfg.reportPath, JSON.stringify(report, null, 2), "utf-8");

  console.log(`\nSaved model:  ${cfg.outPath} (${sizeMb.toFixed(2)} MB)`);
  console.log(`Saved report: ${cfg.reportPath}`);

  // Quick smoke test on canonical answers & key paraphrases
  const decodeAnswer = (canonicalPrompt: string) => {
    const ctx = tokenizer.encode(canonicalPrompt);
    let out = "";
    for (let i = 0; i < 85; i++) {
      const { id } = model!.sampleNextToken(ctx, {
        temperature: 0.1,
        topK: 1,
        topP: 1,
      });
      ctx.push(id);
      out += tokenizer.vocab[id] ?? "";
      if (out.includes("\n")) {
        out = out.split("\n")[0];
        break;
      }
    }
    return out.trim();
  };

  let exactCount = 0;
  for (const e of allEntries) {
    if (decodeAnswer(`질문: ${e.canonical}\n답변: `) === e.answer) exactCount++;
  }
  console.log(`Canonical exact GPT decode match: ${exactCount}/${allEntries.length}`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
