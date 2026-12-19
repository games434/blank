import type { SerializedIntentEncoder } from "./encoder";

export interface ModelConfig {
  vocabSize: number;
  blockSize: number; // Max context window length (T)
  nLayer: number; // Number of Transformer decoder blocks
  nHead: number; // Number of attention heads (must divide nEmbd)
  nEmbd: number; // Embedding dimension (D)
}

export interface SerializedBlock {
  ln1W: number[];
  ln1B: number[];
  qkvW: number[]; // shape (3 * nEmbd, nEmbd), row-major
  qkvB: number[];
  projW: number[];
  projB: number[];
  ln2W: number[];
  ln2B: number[];
  fcW: number[];
  fcB: number[];
  fcpW: number[];
  fcpB: number[];
}

export interface LossPoint {
  step: number;
  trainLoss: number;
  valLoss?: number;
}

export interface SerializedModel {
  format: "yeobaek-gpt-v1";
  name: string;
  source: "browser" | "colab";
  createdAt: number;
  config: ModelConfig;
  vocab: string[];
  step: number;
  finalLoss: number | null;
  lossHistory: LossPoint[];
  weights: {
    wte: number[];
    wpe: number[];
    blocks: SerializedBlock[];
    lnfW: number[];
    lnfB: number[];
  };
  /**
   * Optional from-scratch trained Korean Hangul-Jamo + N-gram neural intent encoder
   * bundled alongside TinyGPT for resilient paraphrase & typo understanding.
   */
  encoder?: SerializedIntentEncoder;
}

export interface GenerationOptions {
  maxNewTokens: number;
  temperature: number;
  topK: number;
  topP: number;
  stopStrings?: string[];
}

export interface TokenProb {
  token: string;
  id: number;
  prob: number;
}

export interface ChatTurn {
  id: string;
  role: "user" | "assistant";
  text: string;
  matchedIntent?: string;
  confidence?: number;
  generatedTokens?: number;
  elapsedMs?: number;
  createdAt: number;
}
