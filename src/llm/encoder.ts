import { buildFeatureVector } from "./features.ts";

export interface SerializedIntentEncoder {
  format: "yeobaek-encoder-v1";
  featureVocab: string[];
  idf: number[];
  intents: Array<{
    id: string;
    canonicalPrompt: string; // fed into TinyGPT decoder
    label: string;
  }>;
  hiddenDim: number;
  w1: number[]; // (hiddenDim, numFeatures) — stored compactly
  b1: number[]; // (hiddenDim)
  w2: number[]; // (numIntents, hiddenDim)
  b2: number[]; // (numIntents)
  trainAcc: number;
  valAcc: number;
  finalLoss: number;
  steps: number;
}

export interface IntentPrediction {
  index: number;
  id: string;
  label: string;
  canonicalPrompt: string;
  prob: number;
}

function geluTanh(x: number): number {
  const u = Math.sqrt(2 / Math.PI) * (x + 0.044715 * x * x * x);
  return 0.5 * x * (1 + Math.tanh(u));
}

function geluTanhGrad(x: number): number {
  const x2 = x * x;
  const c = Math.sqrt(2 / Math.PI);
  const u = c * (x + 0.044715 * x2 * x);
  const t = Math.tanh(u);
  return 0.5 * (1 + t) + 0.5 * x * (1 - t * t) * c * (1 + 3 * 0.044715 * x2);
}

function round4(arr: Float32Array): number[] {
  const out = new Array<number>(arr.length);
  for (let i = 0; i < arr.length; i++) {
    out[i] = Math.round(arr[i] * 10000) / 10000;
  }
  return out;
}

/**
 * Pure TypeScript 2-layer Neural Intent Encoder trained from scratch with AdamW.
 * Maps noisy Korean/English user utterances (typos, slang, lowercase, paraphrases)
 * to a calibrated probability distribution over learned topics.
 */
export class NeuralIntentEncoder {
  public readonly featureVocab: string[];
  public readonly vocabIndex: Map<string, number>;
  public readonly idf: Float32Array;
  public readonly intents: SerializedIntentEncoder["intents"];
  public readonly hiddenDim: number;
  public readonly w1: Float32Array;
  public readonly b1: Float32Array;
  public readonly w2: Float32Array;
  public readonly b2: Float32Array;

  public trainAcc = 0;
  public valAcc = 0;
  public finalLoss = 0;
  public steps = 0;

  constructor(
    featureVocab: string[],
    idf: Float32Array,
    intents: SerializedIntentEncoder["intents"],
    hiddenDim = 48,
    seed = 2026
  ) {
    this.featureVocab = featureVocab;
    this.vocabIndex = new Map();
    for (let i = 0; i < featureVocab.length; i++) {
      this.vocabIndex.set(featureVocab[i], i);
    }
    this.idf = idf;
    this.intents = intents;
    this.hiddenDim = hiddenDim;

    const F = featureVocab.length;
    const C = intents.length;
    let s = seed;
    const rand = () => {
      s = (s + 0x6d2b79f5) | 0;
      let t = Math.imul(s ^ (s >>> 15), 1 | s);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
    const randn = () => {
      const u1 = Math.max(1e-7, rand());
      return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * rand());
    };

    this.w1 = new Float32Array(hiddenDim * F);
    const s1 = Math.sqrt(2 / Math.max(1, F));
    for (let i = 0; i < this.w1.length; i++) this.w1[i] = randn() * s1;
    this.b1 = new Float32Array(hiddenDim);

    this.w2 = new Float32Array(C * hiddenDim);
    const s2 = Math.sqrt(2 / Math.max(1, hiddenDim));
    for (let i = 0; i < this.w2.length; i++) this.w2[i] = randn() * s2;
    this.b2 = new Float32Array(C);
  }

  public predict(rawText: string, topK = 5): IntentPrediction[] {
    const { indices, values } = buildFeatureVector(
      rawText,
      this.vocabIndex,
      this.idf
    );
    const H = this.hiddenDim;
    const F = this.featureVocab.length;
    const C = this.intents.length;

    if (indices.length === 0) {
      return [];
    }

    const hAct = new Float32Array(H);
    for (let h = 0; h < H; h++) {
      let acc = this.b1[h];
      const off = h * F;
      for (let i = 0; i < indices.length; i++) {
        acc += values[i] * this.w1[off + indices[i]];
      }
      hAct[h] = geluTanh(acc);
    }

    const logits = new Float32Array(C);
    let maxL = -Infinity;
    for (let c = 0; c < C; c++) {
      let acc = this.b2[c];
      const off = c * H;
      for (let h = 0; h < H; h++) {
        acc += hAct[h] * this.w2[off + h];
      }
      logits[c] = acc;
      if (acc > maxL) maxL = acc;
    }

    let sumExp = 0;
    const probs = new Float32Array(C);
    for (let c = 0; c < C; c++) {
      const e = Math.exp(logits[c] - maxL);
      probs[c] = e;
      sumExp += e;
    }

    const out: IntentPrediction[] = [];
    for (let c = 0; c < C; c++) {
      const intent = this.intents[c];
      out.push({
        index: c,
        id: intent.id,
        label: intent.label,
        canonicalPrompt: intent.canonicalPrompt,
        prob: probs[c] / sumExp,
      });
    }
    out.sort((a, b) => b.prob - a.prob);
    return out.slice(0, topK);
  }

  public train(
    samples: Array<{ text: string; intentIndex: number }>,
    options: {
      steps?: number;
      lr?: number;
      weightDecay?: number;
      featureDropout?: number;
      labelSmoothing?: number;
      seed?: number;
    } = {}
  ): void {
    const steps = options.steps ?? 240;
    const lr = options.lr ?? 0.025;
    const wd = options.weightDecay ?? 0.015;
    const featDrop = options.featureDropout ?? 0.12;
    const smooth = options.labelSmoothing ?? 0.03;

    const F = this.featureVocab.length;
    const H = this.hiddenDim;
    const C = this.intents.length;

    const encoded = samples
      .map((s) => ({
        ...buildFeatureVector(s.text, this.vocabIndex, this.idf),
        label: s.intentIndex,
      }))
      .filter((e) => e.indices.length > 0);

    const g1 = new Float32Array(this.w1.length);
    const gb1 = new Float32Array(H);
    const g2 = new Float32Array(this.w2.length);
    const gb2 = new Float32Array(C);

    const params = [
      { w: this.w1, g: g1, m: new Float32Array(g1.length), v: new Float32Array(g1.length), decay: true },
      { w: this.b1, g: gb1, m: new Float32Array(H), v: new Float32Array(H), decay: false },
      { w: this.w2, g: g2, m: new Float32Array(g2.length), v: new Float32Array(g2.length), decay: true },
      { w: this.b2, g: gb2, m: new Float32Array(C), v: new Float32Array(C), decay: false },
    ];

    const hPre = new Float32Array(H);
    const hAct = new Float32Array(H);
    const dh = new Float32Array(H);
    const logits = new Float32Array(C);
    const dlogits = new Float32Array(C);

    let rng = options.seed ?? 9991;
    const rand = () => {
      rng = (rng + 0x6d2b79f5) | 0;
      let t = Math.imul(rng ^ (rng >>> 15), 1 | rng);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };

    const invN = 1 / Math.max(1, encoded.length);
    const beta1 = 0.9;
    const beta2 = 0.99;

    for (let step = 1; step <= steps; step++) {
      for (const p of params) p.g.fill(0);
      let loss = 0;

      for (let s = 0; s < encoded.length; s++) {
        const sample = encoded[s];
        const { indices, values, label } = sample;
        const dropActive = featDrop > 0 && indices.length > 2;
        const keepScale = dropActive ? 1 / (1 - featDrop) : 1;

        // Forward layer 1
        for (let h = 0; h < H; h++) {
          let acc = this.b1[h];
          const off = h * F;
          for (let i = 0; i < indices.length; i++) {
            if (dropActive && rand() < featDrop) continue;
            acc += values[i] * keepScale * this.w1[off + indices[i]];
          }
          hPre[h] = acc;
          hAct[h] = geluTanh(acc);
        }

        // Forward layer 2
        let maxL = -Infinity;
        for (let c = 0; c < C; c++) {
          let acc = this.b2[c];
          const off = c * H;
          for (let h = 0; h < H; h++) {
            acc += hAct[h] * this.w2[off + h];
          }
          logits[c] = acc;
          if (acc > maxL) maxL = acc;
        }

        let sumExp = 0;
        for (let c = 0; c < C; c++) {
          const e = Math.exp(logits[c] - maxL);
          dlogits[c] = e;
          sumExp += e;
        }
        const invSum = 1 / sumExp;
        for (let c = 0; c < C; c++) {
          const p = dlogits[c] * invSum;
          const target = c === label ? 1 - smooth + smooth / C : smooth / C;
          if (target > 0) {
            loss -= target * Math.log(Math.max(1e-12, p));
          }
          dlogits[c] = (p - target) * invN;
        }

        // Backward layer 2
        dh.fill(0);
        for (let c = 0; c < C; c++) {
          const dl = dlogits[c];
          gb2[c] += dl;
          const off = c * H;
          for (let h = 0; h < H; h++) {
            dh[h] += dl * this.w2[off + h];
            g2[off + h] += dl * hAct[h];
          }
        }

        // Backward layer 1
        for (let h = 0; h < H; h++) {
          const dpre = dh[h] * geluTanhGrad(hPre[h]);
          gb1[h] += dpre;
          const off = h * F;
          for (let i = 0; i < indices.length; i++) {
            g1[off + indices[i]] += dpre * values[i];
          }
        }
      }

      // Cosine LR decay
      const ratio = (step - 1) / Math.max(1, steps - 1);
      const curLr = lr * (0.1 + 0.45 * (1 + Math.cos(Math.PI * ratio)));
      const bc1 = 1 - Math.pow(beta1, step);
      const bc2 = 1 - Math.pow(beta2, step);

      for (const p of params) {
        for (let i = 0; i < p.w.length; i++) {
          const gi = p.g[i];
          p.m[i] = beta1 * p.m[i] + (1 - beta1) * gi;
          p.v[i] = beta2 * p.v[i] + (1 - beta2) * gi * gi;
          const mh = p.m[i] / bc1;
          const vh = p.v[i] / bc2;
          if (p.decay && wd > 0) {
            p.w[i] -= curLr * wd * p.w[i];
          }
          p.w[i] -= curLr * (mh / (Math.sqrt(vh) + 1e-8));
        }
      }

      this.finalLoss = loss * invN;
      this.steps = step;
    }

    // Measure training accuracy
    let correct = 0;
    for (const s of samples) {
      const top = this.predict(s.text, 1)[0];
      if (top && top.index === s.intentIndex) correct++;
    }
    this.trainAcc = correct / Math.max(1, samples.length);
  }

  public serialize(): SerializedIntentEncoder {
    return {
      format: "yeobaek-encoder-v1",
      featureVocab: [...this.featureVocab],
      idf: round4(this.idf),
      intents: [...this.intents],
      hiddenDim: this.hiddenDim,
      w1: round4(this.w1),
      b1: round4(this.b1),
      w2: round4(this.w2),
      b2: round4(this.b2),
      trainAcc: Number(this.trainAcc.toFixed(4)),
      valAcc: Number(this.valAcc.toFixed(4)),
      finalLoss: Number(this.finalLoss.toFixed(4)),
      steps: this.steps,
    };
  }

  static deserialize(data: SerializedIntentEncoder): NeuralIntentEncoder {
    if (!data || data.format !== "yeobaek-encoder-v1") {
      throw new Error("지원되지 않는 인코더 파일 형식입니다.");
    }
    const enc = new NeuralIntentEncoder(
      data.featureVocab,
      Float32Array.from(data.idf),
      data.intents,
      data.hiddenDim,
      1
    );
    enc.w1.set(data.w1);
    enc.b1.set(data.b1);
    enc.w2.set(data.w2);
    enc.b2.set(data.b2);
    enc.trainAcc = data.trainAcc ?? 0;
    enc.valAcc = data.valAcc ?? 0;
    enc.finalLoss = data.finalLoss ?? 0;
    enc.steps = data.steps ?? 0;
    return enc;
  }
}
