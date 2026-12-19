import type {
  GenerationOptions,
  LossPoint,
  ModelConfig,
  SerializedBlock,
  SerializedModel,
  TokenProb,
} from "./types";
import { CharTokenizer } from "./tokenizer";

const SQRT_2_OVER_PI = Math.sqrt(2 / Math.PI);
const LN_EPS = 1e-5;

function randn(seedState: { s: number }): number {
  // Deterministic Mulberry32 + Box-Muller for reproducible from-scratch initialization
  const next = () => {
    seedState.s = (seedState.s + 0x6d2b79f5) | 0;
    let t = Math.imul(seedState.s ^ (seedState.s >>> 15), 1 | seedState.s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const u1 = Math.max(1e-7, next());
  const u2 = next();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

function geluTanh(x: number): number {
  const u = SQRT_2_OVER_PI * (x + 0.044715 * x * x * x);
  return 0.5 * x * (1 + Math.tanh(u));
}

function geluTanhGrad(x: number): number {
  const x2 = x * x;
  const u = SQRT_2_OVER_PI * (x + 0.044715 * x2 * x);
  const t = Math.tanh(u);
  return 0.5 * (1 + t) + 0.5 * x * (1 - t * t) * SQRT_2_OVER_PI * (1 + 3 * 0.044715 * x2);
}

function roundCompact(arr: Float32Array): number[] {
  const out = new Array<number>(arr.length);
  for (let i = 0; i < arr.length; i++) {
    // 5 decimal places keeps JSON compact while preserving inference precision
    out[i] = Math.round(arr[i] * 100000) / 100000;
  }
  return out;
}

interface BlockWeights {
  ln1W: Float32Array;
  ln1B: Float32Array;
  qkvW: Float32Array; // (3D, D)
  qkvB: Float32Array; // (3D)
  projW: Float32Array; // (D, D)
  projB: Float32Array; // (D)
  ln2W: Float32Array;
  ln2B: Float32Array;
  fcW: Float32Array; // (4D, D)
  fcB: Float32Array; // (4D)
  fcpW: Float32Array; // (D, 4D)
  fcpB: Float32Array; // (D)
}

interface BlockCache {
  xIn: Float32Array;
  ln1Out: Float32Array;
  ln1Mean: Float32Array;
  ln1Rstd: Float32Array;
  qkv: Float32Array;
  att: Float32Array; // (H, T, T)
  ctx: Float32Array;
  xMid: Float32Array;
  ln2Out: Float32Array;
  ln2Mean: Float32Array;
  ln2Rstd: Float32Array;
  ffPre: Float32Array;
  ffAct: Float32Array;
}

export interface ParamRef {
  w: Float32Array;
  g: Float32Array;
  m: Float32Array;
  v: Float32Array;
  decay: boolean;
}

export function countParameters(config: {
  vocabSize: number;
  blockSize: number;
  nLayer: number;
  nEmbd: number;
}): number {
  const D = config.nEmbd;
  const FF = 4 * D;
  const embeddings = config.vocabSize * D + config.blockSize * D; // tied lm_head
  const perBlock =
    2 * D + // ln1
    (3 * D * D + 3 * D) + // qkv
    (D * D + D) + // proj
    2 * D + // ln2
    (FF * D + FF) + // fc
    (D * FF + D); // fcp
  const finalLn = 2 * D;
  return embeddings + config.nLayer * perBlock + finalLn;
}

export function estimateJsonSizeMB(params: number): number {
  // ~7.8 bytes per rounded float in JSON array text
  return (params * 7.8) / (1024 * 1024);
}

/**
 * Decoder-only GPT Transformer implemented completely from scratch in TypeScript.
 * Matches the exported PyTorch Google Colab model architecture 1:1.
 */
export class TinyGPT {
  public readonly config: ModelConfig;
  public readonly tokenizer: CharTokenizer;
  public step = 0;
  public lossHistory: LossPoint[] = [];

  public wte: Float32Array; // (V, D) — tied with lm_head
  public wpe: Float32Array; // (blockSize, D)
  public blocks: BlockWeights[];
  public lnfW: Float32Array;
  public lnfB: Float32Array;

  private params: ParamRef[] = [];

  constructor(config: ModelConfig, tokenizer: CharTokenizer, seed = 42) {
    if (config.nEmbd % config.nHead !== 0) {
      throw new Error("임베딩 차원(nEmbd)은 어텐션 헤드 수(nHead)로 나누어떨어져야 합니다.");
    }
    this.config = { ...config };
    this.tokenizer = tokenizer;

    const { vocabSize: V, blockSize: B, nLayer: L, nEmbd: D } = config;
    const FF = 4 * D;
    const rng = { s: seed };

    const initMatrix = (len: number, std = 0.02): Float32Array => {
      const a = new Float32Array(len);
      for (let i = 0; i < len; i++) a[i] = randn(rng) * std;
      return a;
    };
    const initOnes = (len: number): Float32Array => {
      const a = new Float32Array(len);
      a.fill(1);
      return a;
    };
    const initZeros = (len: number): Float32Array => new Float32Array(len);

    const residStd = 0.02 / Math.sqrt(2 * Math.max(1, L));

    this.wte = initMatrix(V * D, 0.02);
    this.wpe = initMatrix(B * D, 0.02);
    this.blocks = [];

    for (let l = 0; l < L; l++) {
      this.blocks.push({
        ln1W: initOnes(D),
        ln1B: initZeros(D),
        qkvW: initMatrix(3 * D * D, 0.02),
        qkvB: initZeros(3 * D),
        projW: initMatrix(D * D, residStd),
        projB: initZeros(D),
        ln2W: initOnes(D),
        ln2B: initZeros(D),
        fcW: initMatrix(FF * D, 0.02),
        fcB: initZeros(FF),
        fcpW: initMatrix(D * FF, residStd),
        fcpB: initZeros(D),
      });
    }

    this.lnfW = initOnes(D);
    this.lnfB = initZeros(D);
    this.rebuildOptimizerState();
  }

  private rebuildOptimizerState(): void {
    this.params = [];
    const register = (w: Float32Array, decay: boolean) => {
      this.params.push({
        w,
        g: new Float32Array(w.length),
        m: new Float32Array(w.length),
        v: new Float32Array(w.length),
        decay,
      });
    };

    register(this.wte, true);
    register(this.wpe, true);
    for (const blk of this.blocks) {
      register(blk.ln1W, false);
      register(blk.ln1B, false);
      register(blk.qkvW, true);
      register(blk.qkvB, false);
      register(blk.projW, true);
      register(blk.projB, false);
      register(blk.ln2W, false);
      register(blk.ln2B, false);
      register(blk.fcW, true);
      register(blk.fcB, false);
      register(blk.fcpW, true);
      register(blk.fcpB, false);
    }
    register(this.lnfW, false);
    register(this.lnfB, false);
  }

  private getGradFor(weight: Float32Array): Float32Array {
    const found = this.params.find((p) => p.w === weight);
    if (!found) throw new Error("Missing grad buffer");
    return found.g;
  }

  public zeroGrad(): void {
    for (const p of this.params) p.g.fill(0);
  }

  public getParamCount(): number {
    let total = 0;
    for (const p of this.params) total += p.w.length;
    return total;
  }

  /**
   * Forward pass for a single token sequence `tokens` of length T (<= blockSize).
   * Returns logits (T * V) and optional caches for exact backward pass.
   */
  public forward(
    tokens: number[],
    withCache = false
  ): {
    logits: Float32Array;
    cache?: {
      tokens: number[];
      blocks: BlockCache[];
      lnfIn: Float32Array;
      lnfOut: Float32Array;
      lnfMean: Float32Array;
      lnfRstd: Float32Array;
    };
  } {
    const T = tokens.length;
    const { vocabSize: V, blockSize: maxT, nLayer: L, nHead: H, nEmbd: D } = this.config;
    if (T === 0 || T > maxT) {
      throw new Error(`시퀀스 길이(${T})가 컨텍스트 범위(1..${maxT})를 벗어났습니다.`);
    }
    const hd = D / H;
    const invSqrtHd = 1 / Math.sqrt(hd);
    const FF = 4 * D;

    // 1. Embeddings
    let x = new Float32Array(T * D);
    for (let t = 0; t < T; t++) {
      const tokOff = tokens[t] * D;
      const posOff = t * D;
      for (let d = 0; d < D; d++) {
        x[posOff + d] = this.wte[tokOff + d] + this.wpe[posOff + d];
      }
    }

    const blockCaches: BlockCache[] = [];

    // 2. Transformer blocks
    for (let l = 0; l < L; l++) {
      const blk = this.blocks[l];
      const xIn = withCache ? x.slice() : x;

      // LN1
      const ln1Out = new Float32Array(T * D);
      const ln1Mean = new Float32Array(T);
      const ln1Rstd = new Float32Array(T);
      layerNormForward(x, blk.ln1W, blk.ln1B, T, D, ln1Out, ln1Mean, ln1Rstd);

      // QKV projection
      const qkv = new Float32Array(T * 3 * D);
      linearForward(ln1Out, blk.qkvW, blk.qkvB, T, D, 3 * D, qkv);

      // Causal multi-head self-attention
      const att = new Float32Array(H * T * T);
      const ctx = new Float32Array(T * D);
      for (let h = 0; h < H; h++) {
        const ho = h * hd;
        const hBase = h * T * T;
        for (let t = 0; t < T; t++) {
          const t3 = t * 3 * D + ho;
          const rowBase = hBase + t * T;
          let maxScore = -Infinity;
          for (let s = 0; s <= t; s++) {
            const s3 = s * 3 * D + D + ho;
            let dot = 0;
            for (let j = 0; j < hd; j++) {
              dot += qkv[t3 + j] * qkv[s3 + j];
            }
            const sc = dot * invSqrtHd;
            att[rowBase + s] = sc;
            if (sc > maxScore) maxScore = sc;
          }
          let sumExp = 0;
          for (let s = 0; s <= t; s++) {
            const e = Math.exp(att[rowBase + s] - maxScore);
            att[rowBase + s] = e;
            sumExp += e;
          }
          const invSum = 1 / sumExp;
          for (let s = 0; s <= t; s++) {
            att[rowBase + s] *= invSum;
          }

          const ctxOff = t * D + ho;
          for (let s = 0; s <= t; s++) {
            const a = att[rowBase + s];
            const vOff = s * 3 * D + 2 * D + ho;
            for (let j = 0; j < hd; j++) {
              ctx[ctxOff + j] += a * qkv[vOff + j];
            }
          }
        }
      }

      // Attention output projection + residual
      const attnOut = new Float32Array(T * D);
      linearForward(ctx, blk.projW, blk.projB, T, D, D, attnOut);
      const xMid = new Float32Array(T * D);
      for (let i = 0; i < T * D; i++) xMid[i] = x[i] + attnOut[i];

      // LN2
      const ln2Out = new Float32Array(T * D);
      const ln2Mean = new Float32Array(T);
      const ln2Rstd = new Float32Array(T);
      layerNormForward(xMid, blk.ln2W, blk.ln2B, T, D, ln2Out, ln2Mean, ln2Rstd);

      // MLP (fc -> GELU -> fcp) + residual
      const ffPre = new Float32Array(T * FF);
      linearForward(ln2Out, blk.fcW, blk.fcB, T, D, FF, ffPre);
      const ffAct = new Float32Array(T * FF);
      for (let i = 0; i < T * FF; i++) ffAct[i] = geluTanh(ffPre[i]);
      const ffOut = new Float32Array(T * D);
      linearForward(ffAct, blk.fcpW, blk.fcpB, T, FF, D, ffOut);

      const xNext = new Float32Array(T * D);
      for (let i = 0; i < T * D; i++) xNext[i] = xMid[i] + ffOut[i];
      x = xNext;

      if (withCache) {
        blockCaches.push({
          xIn,
          ln1Out,
          ln1Mean,
          ln1Rstd,
          qkv,
          att,
          ctx,
          xMid,
          ln2Out,
          ln2Mean,
          ln2Rstd,
          ffPre,
          ffAct,
        });
      }
    }

    // 3. Final LN
    const lnfOut = new Float32Array(T * D);
    const lnfMean = new Float32Array(T);
    const lnfRstd = new Float32Array(T);
    layerNormForward(x, this.lnfW, this.lnfB, T, D, lnfOut, lnfMean, lnfRstd);

    // 4. Tied LM Head (logits = lnfOut @ wte.T)
    const logits = new Float32Array(T * V);
    for (let t = 0; t < T; t++) {
      const hOff = t * D;
      const lOff = t * V;
      for (let v = 0; v < V; v++) {
        const wOff = v * D;
        let dot = 0;
        for (let d = 0; d < D; d++) {
          dot += lnfOut[hOff + d] * this.wte[wOff + d];
        }
        logits[lOff + v] = dot;
      }
    }

    if (withCache) {
      return {
        logits,
        cache: { tokens, blocks: blockCaches, lnfIn: x, lnfOut, lnfMean, lnfRstd },
      };
    }
    return { logits };
  }

  /**
   * Computes cross-entropy loss and accumulates exact analytical gradients into param buffers.
   */
  public forwardBackward(
    tokens: number[],
    targets: number[],
    lossScale = 1
  ): number {
    const T = tokens.length;
    const { vocabSize: V, nLayer: L, nHead: H, nEmbd: D } = this.config;
    const hd = D / H;
    const invSqrtHd = 1 / Math.sqrt(hd);
    const FF = 4 * D;

    const { logits, cache } = this.forward(tokens, true);
    if (!cache) throw new Error("Missing forward cache");

    // Softmax + cross-entropy loss + dlogits
    const dlogits = new Float32Array(T * V);
    let loss = 0;
    const invScale = lossScale / T;

    for (let t = 0; t < T; t++) {
      const lOff = t * V;
      let maxL = -Infinity;
      for (let v = 0; v < V; v++) {
        if (logits[lOff + v] > maxL) maxL = logits[lOff + v];
      }
      let sumExp = 0;
      for (let v = 0; v < V; v++) {
        const e = Math.exp(logits[lOff + v] - maxL);
        dlogits[lOff + v] = e;
        sumExp += e;
      }
      const invSum = 1 / sumExp;
      const target = targets[t];
      for (let v = 0; v < V; v++) {
        const p = dlogits[lOff + v] * invSum;
        if (v === target) {
          loss += -Math.log(Math.max(1e-12, p));
          dlogits[lOff + v] = (p - 1) * invScale;
        } else {
          dlogits[lOff + v] = p * invScale;
        }
      }
    }

    // LM Head backward (tied with wte)
    const dLnfOut = new Float32Array(T * D);
    const dWte = this.getGradFor(this.wte);
    for (let t = 0; t < T; t++) {
      const lOff = t * V;
      const hOff = t * D;
      for (let v = 0; v < V; v++) {
        const dl = dlogits[lOff + v];
        if (dl === 0) continue;
        const wOff = v * D;
        for (let d = 0; d < D; d++) {
          dLnfOut[hOff + d] += dl * this.wte[wOff + d];
          dWte[wOff + d] += dl * cache.lnfOut[hOff + d];
        }
      }
    }

    // Final LN backward
    let dx = new Float32Array(T * D);
    layerNormBackward(
      dLnfOut,
      cache.lnfIn,
      this.lnfW,
      cache.lnfMean,
      cache.lnfRstd,
      T,
      D,
      dx,
      this.getGradFor(this.lnfW),
      this.getGradFor(this.lnfB)
    );

    // Reverse Transformer blocks
    const dAtt = new Float32Array(T);
    const dScore = new Float32Array(T);

    for (let l = L - 1; l >= 0; l--) {
      const blk = this.blocks[l];
      const bc = cache.blocks[l];

      // MLP residual split
      const dxMid = dx.slice();

      // fcp backward
      const dFfAct = new Float32Array(T * FF);
      linearBackward(
        dx,
        bc.ffAct,
        blk.fcpW,
        T,
        FF,
        D,
        dFfAct,
        this.getGradFor(blk.fcpW),
        this.getGradFor(blk.fcpB)
      );

      // GELU backward
      const dFfPre = new Float32Array(T * FF);
      for (let i = 0; i < T * FF; i++) {
        dFfPre[i] = dFfAct[i] * geluTanhGrad(bc.ffPre[i]);
      }

      // fc backward
      const dLn2Out = new Float32Array(T * D);
      linearBackward(
        dFfPre,
        bc.ln2Out,
        blk.fcW,
        T,
        D,
        FF,
        dLn2Out,
        this.getGradFor(blk.fcW),
        this.getGradFor(blk.fcB)
      );

      // LN2 backward accumulates into dxMid
      layerNormBackward(
        dLn2Out,
        bc.xMid,
        blk.ln2W,
        bc.ln2Mean,
        bc.ln2Rstd,
        T,
        D,
        dxMid,
        this.getGradFor(blk.ln2W),
        this.getGradFor(blk.ln2B)
      );

      // Attention residual split
      const dxIn = dxMid.slice();

      // proj backward
      const dCtx = new Float32Array(T * D);
      linearBackward(
        dxMid,
        bc.ctx,
        blk.projW,
        T,
        D,
        D,
        dCtx,
        this.getGradFor(blk.projW),
        this.getGradFor(blk.projB)
      );

      // Causal Multi-Head Attention backward
      const dQkv = new Float32Array(T * 3 * D);
      for (let h = 0; h < H; h++) {
        const ho = h * hd;
        const hBase = h * T * T;
        for (let t = 0; t < T; t++) {
          const rowBase = hBase + t * T;
          const ctxOff = t * D + ho;
          const qOff = t * 3 * D + ho;

          let sumADa = 0;
          for (let s = 0; s <= t; s++) {
            const vOff = s * 3 * D + 2 * D + ho;
            const a = bc.att[rowBase + s];
            let dot = 0;
            for (let j = 0; j < hd; j++) {
              const dc = dCtx[ctxOff + j];
              dQkv[vOff + j] += a * dc;
              dot += dc * bc.qkv[vOff + j];
            }
            dAtt[s] = dot;
            sumADa += a * dot;
          }

          for (let s = 0; s <= t; s++) {
            dScore[s] = bc.att[rowBase + s] * (dAtt[s] - sumADa) * invSqrtHd;
          }

          for (let s = 0; s <= t; s++) {
            const kOff = s * 3 * D + D + ho;
            const ds = dScore[s];
            for (let j = 0; j < hd; j++) {
              dQkv[qOff + j] += ds * bc.qkv[kOff + j];
              dQkv[kOff + j] += ds * bc.qkv[qOff + j];
            }
          }
        }
      }

      // qkv backward
      const dLn1Out = new Float32Array(T * D);
      linearBackward(
        dQkv,
        bc.ln1Out,
        blk.qkvW,
        T,
        D,
        3 * D,
        dLn1Out,
        this.getGradFor(blk.qkvW),
        this.getGradFor(blk.qkvB)
      );

      // LN1 backward accumulates into dxIn
      layerNormBackward(
        dLn1Out,
        bc.xIn,
        blk.ln1W,
        bc.ln1Mean,
        bc.ln1Rstd,
        T,
        D,
        dxIn,
        this.getGradFor(blk.ln1W),
        this.getGradFor(blk.ln1B)
      );

      dx = dxIn;
    }

    // Embedding backward
    const dWpe = this.getGradFor(this.wpe);
    for (let t = 0; t < T; t++) {
      const tokOff = tokens[t] * D;
      const posOff = t * D;
      for (let d = 0; d < D; d++) {
        const g = dx[posOff + d];
        dWte[tokOff + d] += g;
        dWpe[posOff + d] += g;
      }
    }

    return loss / T;
  }

  /**
   * Computes validation loss without building grads.
   */
  public evaluateLoss(data: number[], evalBatches = 6): number {
    const T = Math.min(this.config.blockSize, data.length - 1);
    if (T <= 0) return 0;
    const V = this.config.vocabSize;
    let totalLoss = 0;
    const maxStart = data.length - T - 1;

    for (let b = 0; b < evalBatches; b++) {
      const start = Math.floor(Math.random() * Math.max(1, maxStart + 1));
      const tokens = data.slice(start, start + T);
      const targets = data.slice(start + 1, start + T + 1);
      const { logits } = this.forward(tokens, false);

      let batchLoss = 0;
      for (let t = 0; t < T; t++) {
        const lOff = t * V;
        let maxL = -Infinity;
        for (let v = 0; v < V; v++) {
          if (logits[lOff + v] > maxL) maxL = logits[lOff + v];
        }
        let sumExp = 0;
        for (let v = 0; v < V; v++) sumExp += Math.exp(logits[lOff + v] - maxL);
        const logProb = logits[lOff + targets[t]] - maxL - Math.log(sumExp);
        batchLoss -= logProb;
      }
      totalLoss += batchLoss / T;
    }

    return totalLoss / evalBatches;
  }

  /**
   * One AdamW step with global gradient norm clipping.
   */
  public adamStep(
    lr: number,
    weightDecay = 0.01,
    beta1 = 0.9,
    beta2 = 0.95,
    eps = 1e-8,
    maxGradNorm = 1.0
  ): void {
    // Global L2 gradient clipping
    let normSq = 0;
    for (const p of this.params) {
      for (let i = 0; i < p.g.length; i++) {
        normSq += p.g[i] * p.g[i];
      }
    }
    const norm = Math.sqrt(normSq);
    const clip = norm > maxGradNorm ? maxGradNorm / (norm + 1e-6) : 1.0;

    this.step += 1;
    const bc1 = 1 - Math.pow(beta1, this.step);
    const bc2 = 1 - Math.pow(beta2, this.step);

    for (const p of this.params) {
      const { w, g, m, v, decay } = p;
      for (let i = 0; i < w.length; i++) {
        const gi = g[i] * clip;
        const mi = beta1 * m[i] + (1 - beta1) * gi;
        const vi = beta2 * v[i] + (1 - beta2) * gi * gi;
        m[i] = mi;
        v[i] = vi;
        const mHat = mi / bc1;
        const vHat = vi / bc2;
        if (decay && weightDecay > 0) {
          w[i] -= lr * weightDecay * w[i];
        }
        w[i] -= lr * (mHat / (Math.sqrt(vHat) + eps));
      }
    }
  }

  /**
   * Predict next-token probabilities for the final position of `promptText`.
   */
  public predictNextTokenProbs(
    promptIds: number[],
    temperature = 0.8,
    topCount = 8
  ): TokenProb[] {
    const V = this.config.vocabSize;
    const context =
      promptIds.length > 0
        ? promptIds.slice(-this.config.blockSize)
        : [0];
    const { logits } = this.forward(context, false);
    const offset = (context.length - 1) * V;

    const scaled = new Float32Array(V);
    const invTemp = temperature > 0.05 ? 1 / temperature : 100;
    let maxL = -Infinity;
    for (let v = 0; v < V; v++) {
      const val = logits[offset + v] * invTemp;
      scaled[v] = val;
      if (val > maxL) maxL = val;
    }

    let sumExp = 0;
    for (let v = 0; v < V; v++) {
      const e = Math.exp(scaled[v] - maxL);
      scaled[v] = e;
      sumExp += e;
    }

    const items: TokenProb[] = [];
    for (let v = 0; v < V; v++) {
      items.push({
        id: v,
        token: this.tokenizer.vocab[v] ?? "",
        prob: scaled[v] / sumExp,
      });
    }
    items.sort((a, b) => b.prob - a.prob);
    return items.slice(0, topCount);
  }

  /**
   * Samples the next token id using temperature, top-k, and top-p (nucleus) sampling.
   */
  public sampleNextToken(
    contextIds: number[],
    options: Pick<GenerationOptions, "temperature" | "topK" | "topP">
  ): { id: number; topProbs: TokenProb[] } {
    const V = this.config.vocabSize;
    const ctx =
      contextIds.length > 0
        ? contextIds.slice(-this.config.blockSize)
        : [0];
    const { logits } = this.forward(ctx, false);
    const offset = (ctx.length - 1) * V;

    const temp = Math.max(0.05, options.temperature);
    const candidates: Array<{ id: number; logit: number }> = new Array(V);
    for (let v = 0; v < V; v++) {
      candidates[v] = { id: v, logit: logits[offset + v] / temp };
    }
    candidates.sort((a, b) => b.logit - a.logit);

    const k = options.topK > 0 ? Math.min(V, options.topK) : V;
    const topKItems = candidates.slice(0, k);
    const maxL = topKItems[0].logit;

    let sumExp = 0;
    const probs = new Array<number>(topKItems.length);
    for (let i = 0; i < topKItems.length; i++) {
      const e = Math.exp(topKItems[i].logit - maxL);
      probs[i] = e;
      sumExp += e;
    }
    for (let i = 0; i < probs.length; i++) probs[i] /= sumExp;

    // Nucleus (top-p) filtering
    const topP = Math.min(1, Math.max(0.05, options.topP));
    let cumulative = 0;
    let keepLen = probs.length;
    for (let i = 0; i < probs.length; i++) {
      cumulative += probs[i];
      if (cumulative >= topP) {
        keepLen = i + 1;
        break;
      }
    }

    let keptSum = 0;
    for (let i = 0; i < keepLen; i++) keptSum += probs[i];

    const r = Math.random() * keptSum;
    let acc = 0;
    let chosenId = topKItems[0].id;
    for (let i = 0; i < keepLen; i++) {
      acc += probs[i];
      if (r <= acc) {
        chosenId = topKItems[i].id;
        break;
      }
    }

    const topProbs: TokenProb[] = topKItems.slice(0, Math.min(6, keepLen)).map((item, idx) => ({
      id: item.id,
      token: this.tokenizer.vocab[item.id] ?? "",
      prob: probs[idx],
    }));

    return { id: chosenId, topProbs };
  }

  public serialize(name: string, source: "browser" | "colab" = "browser"): SerializedModel {
    const lastLoss =
      this.lossHistory.length > 0
        ? this.lossHistory[this.lossHistory.length - 1].trainLoss
        : null;

    return {
      format: "yeobaek-gpt-v1",
      name,
      source,
      createdAt: Date.now(),
      config: { ...this.config },
      vocab: [...this.tokenizer.vocab],
      step: this.step,
      finalLoss: lastLoss,
      lossHistory: [...this.lossHistory],
      weights: {
        wte: roundCompact(this.wte),
        wpe: roundCompact(this.wpe),
        blocks: this.blocks.map((b): SerializedBlock => ({
          ln1W: roundCompact(b.ln1W),
          ln1B: roundCompact(b.ln1B),
          qkvW: roundCompact(b.qkvW),
          qkvB: roundCompact(b.qkvB),
          projW: roundCompact(b.projW),
          projB: roundCompact(b.projB),
          ln2W: roundCompact(b.ln2W),
          ln2B: roundCompact(b.ln2B),
          fcW: roundCompact(b.fcW),
          fcB: roundCompact(b.fcB),
          fcpW: roundCompact(b.fcpW),
          fcpB: roundCompact(b.fcpB),
        })),
        lnfW: roundCompact(this.lnfW),
        lnfB: roundCompact(this.lnfB),
      },
    };
  }

  static deserialize(data: SerializedModel): TinyGPT {
    if (!data || data.format !== "yeobaek-gpt-v1") {
      throw new Error("지원되지 않는 모델 파일 형식입니다. (yeobaek-gpt-v1 JSON 필요)");
    }
    const { config, vocab, weights } = data;
    if (!config || !Array.isArray(vocab) || !weights || !Array.isArray(weights.blocks)) {
      throw new Error("모델 파일이 손상되었거나 필수 필드가 누락되었습니다.");
    }
    if (vocab.length !== config.vocabSize) {
      throw new Error(
        `어휘 크기 불일치: config.vocabSize=${config.vocabSize}, vocab.length=${vocab.length}`
      );
    }
    if (weights.blocks.length !== config.nLayer) {
      throw new Error(
        `레이어 수 불일치: config.nLayer=${config.nLayer}, blocks=${weights.blocks.length}`
      );
    }

    const D = config.nEmbd;
    const FF = 4 * D;
    const tokenizer = new CharTokenizer(vocab);
    const model = new TinyGPT(config, tokenizer, 1);

    const expectLen = (arr: number[], expected: number, label: string): Float32Array => {
      if (!Array.isArray(arr) || arr.length !== expected) {
        throw new Error(`가중치 크기 불일치(${label}): ${arr?.length} ≠ ${expected}`);
      }
      return Float32Array.from(arr);
    };

    model.wte = expectLen(weights.wte, config.vocabSize * D, "wte");
    model.wpe = expectLen(weights.wpe, config.blockSize * D, "wpe");
    model.blocks = weights.blocks.map((b, i) => ({
      ln1W: expectLen(b.ln1W, D, `blocks[${i}].ln1W`),
      ln1B: expectLen(b.ln1B, D, `blocks[${i}].ln1B`),
      qkvW: expectLen(b.qkvW, 3 * D * D, `blocks[${i}].qkvW`),
      qkvB: expectLen(b.qkvB, 3 * D, `blocks[${i}].qkvB`),
      projW: expectLen(b.projW, D * D, `blocks[${i}].projW`),
      projB: expectLen(b.projB, D, `blocks[${i}].projB`),
      ln2W: expectLen(b.ln2W, D, `blocks[${i}].ln2W`),
      ln2B: expectLen(b.ln2B, D, `blocks[${i}].ln2B`),
      fcW: expectLen(b.fcW, FF * D, `blocks[${i}].fcW`),
      fcB: expectLen(b.fcB, FF, `blocks[${i}].fcB`),
      fcpW: expectLen(b.fcpW, D * FF, `blocks[${i}].fcpW`),
      fcpB: expectLen(b.fcpB, D, `blocks[${i}].fcpB`),
    }));
    model.lnfW = expectLen(weights.lnfW, D, "lnfW");
    model.lnfB = expectLen(weights.lnfB, D, "lnfB");
    model.step = typeof data.step === "number" ? data.step : 0;
    model.lossHistory = Array.isArray(data.lossHistory) ? data.lossHistory : [];
    model.rebuildOptimizerState();

    return model;
  }
}

// ---------- Low-level kernel helpers ----------

function layerNormForward(
  x: Float32Array,
  w: Float32Array,
  b: Float32Array,
  T: number,
  D: number,
  out: Float32Array,
  meanOut: Float32Array,
  rstdOut: Float32Array
): void {
  for (let t = 0; t < T; t++) {
    const off = t * D;
    let sum = 0;
    for (let d = 0; d < D; d++) sum += x[off + d];
    const mean = sum / D;
    let varSum = 0;
    for (let d = 0; d < D; d++) {
      const diff = x[off + d] - mean;
      varSum += diff * diff;
    }
    const rstd = 1 / Math.sqrt(varSum / D + LN_EPS);
    meanOut[t] = mean;
    rstdOut[t] = rstd;
    for (let d = 0; d < D; d++) {
      out[off + d] = (x[off + d] - mean) * rstd * w[d] + b[d];
    }
  }
}

function layerNormBackward(
  dout: Float32Array,
  x: Float32Array,
  w: Float32Array,
  meanArr: Float32Array,
  rstdArr: Float32Array,
  T: number,
  D: number,
  dx: Float32Array,
  dw: Float32Array,
  db: Float32Array
): void {
  for (let t = 0; t < T; t++) {
    const off = t * D;
    const mean = meanArr[t];
    const rstd = rstdArr[t];
    let c1 = 0;
    let c2 = 0;
    for (let d = 0; d < D; d++) {
      const xhat = (x[off + d] - mean) * rstd;
      const g = dout[off + d];
      dw[d] += g * xhat;
      db[d] += g;
      const dxhat = g * w[d];
      c1 += dxhat;
      c2 += dxhat * xhat;
    }
    c1 /= D;
    c2 /= D;
    for (let d = 0; d < D; d++) {
      const xhat = (x[off + d] - mean) * rstd;
      const dxhat = dout[off + d] * w[d];
      dx[off + d] += rstd * (dxhat - c1 - xhat * c2);
    }
  }
}

function linearForward(
  x: Float32Array,
  w: Float32Array,
  b: Float32Array,
  T: number,
  inDim: number,
  outDim: number,
  out: Float32Array
): void {
  for (let t = 0; t < T; t++) {
    const xOff = t * inDim;
    const yOff = t * outDim;
    for (let o = 0; o < outDim; o++) {
      const wOff = o * inDim;
      let acc = b[o];
      for (let i = 0; i < inDim; i++) {
        acc += x[xOff + i] * w[wOff + i];
      }
      out[yOff + o] = acc;
    }
  }
}

function linearBackward(
  dout: Float32Array,
  x: Float32Array,
  w: Float32Array,
  T: number,
  inDim: number,
  outDim: number,
  dx: Float32Array,
  dw: Float32Array,
  db: Float32Array
): void {
  for (let t = 0; t < T; t++) {
    const xOff = t * inDim;
    const yOff = t * outDim;
    for (let o = 0; o < outDim; o++) {
      const g = dout[yOff + o];
      db[o] += g;
      const wOff = o * inDim;
      for (let i = 0; i < inDim; i++) {
        dx[xOff + i] += g * w[wOff + i];
        dw[wOff + i] += g * x[xOff + i];
      }
    }
  }
}
