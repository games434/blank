/**
 * Korean Hangul Jamo decomposition + normalization + n-gram feature extraction.
 * Works purely from character math (no external dictionary or API).
 */

const CHO = [
  "ㄱ", "ㄲ", "ㄴ", "ㄷ", "ㄸ", "ㄹ", "ㅁ", "ㅂ", "ㅃ", "ㅅ",
  "ㅆ", "ㅇ", "ㅈ", "ㅉ", "ㅊ", "ㅋ", "ㅌ", "ㅍ", "ㅎ",
];
const JUNG = [
  "ㅏ", "ㅐ", "ㅑ", "ㅒ", "ㅓ", "ㅔ", "ㅕ", "ㅖ", "ㅗ", "ㅘ",
  "ㅙ", "ㅚ", "ㅛ", "ㅜ", "ㅝ", "ㅞ", "ㅟ", "ㅠ", "ㅡ", "ㅢ", "ㅣ",
];
const JONG = [
  "", "ㄱ", "ㄲ", "ㄳ", "ㄴ", "ㄵ", "ㄶ", "ㄷ", "ㄹ", "ㄺ",
  "ㄻ", "ㄼ", "ㄽ", "ㄾ", "ㄿ", "ㅀ", "ㅁ", "ㅂ", "ㅄ", "ㅅ",
  "ㅆ", "ㅇ", "ㅈ", "ㅊ", "ㅋ", "ㅌ", "ㅍ", "ㅎ",
];

export function normalizeText(input: string): string {
  return input
    .toLowerCase()
    .replace(/([ㅋㅎㅠㅜㅇ])\1{2,}/g, "$1$1")
    .replace(/([!?.~])\1+/g, "$1")
    .replace(/[.,!?;:~"'`()\[\]{}<>\/\\|@#$%^&*_+=-]+/g, " ")
    .replace(/\s+/g, " ")
    .trim();
}

export function decomposeHangul(text: string): string {
  let out = "";
  for (let i = 0; i < text.length; i++) {
    const code = text.charCodeAt(i);
    if (code >= 0xac00 && code <= 0xd7a3) {
      const idx = code - 0xac00;
      const cho = Math.floor(idx / 588);
      const jung = Math.floor((idx % 588) / 28);
      const jong = idx % 28;
      out += CHO[cho] + JUNG[jung] + JONG[jong];
    } else {
      out += text[i];
    }
  }
  return out;
}

/**
 * Extracts multi-scale features for Korean/English robustness:
 * - word tokens (exact lexical match)
 * - char 2-grams & 3-grams (handles spacing & partial phrasing)
 * - Hangul Jamo 2-grams & 3-grams (handles typos, conjugations, verb endings)
 * - single tokens for ultra-short inputs like "ㅇ", "ㅋ", "ㅎ"
 */
export function extractFeatures(rawText: string): Map<string, number> {
  const norm = normalizeText(rawText);
  const feats = new Map<string, number>();
  if (!norm) return feats;

  const add = (key: string, weight: number) => {
    feats.set(key, (feats.get(key) ?? 0) + weight);
  };

  const STOPWORDS = new Set([
    "너", "넌", "너는", "너가", "네가", "니가", "당신", "나", "난", "나는", "내가",
    "그", "그럼", "그러면", "근데", "아니", "도대체", "도데체", "진짜", "정말",
    "좀", "한번", "지금", "오늘", "뭐", "뭐야", "뭐임", "뭔데", "뭔가",
  ]);

  const words = norm.split(" ").filter(Boolean);
  for (const w of words) {
    const isStop = STOPWORDS.has(w);
    const factor = isStop ? 0.25 : 1.0;

    add(`w:${w}`, 2.1 * factor);
    if (w.length === 1 && !isStop) {
      add(`c1:${w}`, 2.2);
    }
    const bw = `<${w}>`;
    for (let i = 0; i <= bw.length - 2; i++) {
      add(`c2:${bw.slice(i, i + 2)}`, 1.0 * factor);
    }
    for (let i = 0; i <= bw.length - 3; i++) {
      add(`c3:${bw.slice(i, i + 3)}`, 1.3 * factor);
    }

    const jamo = decomposeHangul(w);
    const bj = `<${jamo}>`;
    for (let i = 0; i <= bj.length - 2; i++) {
      add(`j2:${bj.slice(i, i + 2)}`, 0.45 * factor);
    }
    for (let i = 0; i <= bj.length - 3; i++) {
      add(`j3:${bj.slice(i, i + 3)}`, 0.7 * factor);
    }
  }

  // Cross-word compact char n-grams (handles "할수있는" vs "할 수 있는")
  const compact = norm.replace(/\s+/g, "");
  if (compact.length >= 2) {
    for (let i = 0; i <= compact.length - 2; i++) {
      add(`x2:${compact.slice(i, i + 2)}`, 0.65);
    }
  }
  if (compact.length >= 3) {
    for (let i = 0; i <= compact.length - 3; i++) {
      add(`x3:${compact.slice(i, i + 3)}`, 0.95);
    }
  }
  if (compact.length >= 4) {
    for (let i = 0; i <= compact.length - 4; i++) {
      add(`x4:${compact.slice(i, i + 4)}`, 1.2);
    }
  }

  return feats;
}

export function buildFeatureVector(
  rawText: string,
  vocabIndex: Map<string, number>,
  idf?: Float32Array | number[]
): { indices: number[]; values: number[] } {
  const feats = extractFeatures(rawText);
  const indices: number[] = [];
  const values: number[] = [];
  let normSq = 0;

  for (const [k, tf] of feats.entries()) {
    const idx = vocabIndex.get(k);
    if (idx === undefined) continue;
    const w = tf * (idf ? idf[idx] : 1);
    indices.push(idx);
    values.push(w);
    normSq += w * w;
  }

  const invNorm = normSq > 0 ? 1 / Math.sqrt(normSq) : 0;
  for (let i = 0; i < values.length; i++) {
    values[i] *= invNorm;
  }

  return { indices, values };
}
