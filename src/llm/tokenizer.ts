/**
 * Pure character-level tokenizer built directly from training text.
 * Zero external vocabulary files, works cleanly for Korean Hangul, English, code, and symbols.
 */
export class CharTokenizer {
  public readonly vocab: string[];
  public readonly stoi: Map<string, number>;

  constructor(vocab: string[]) {
    this.vocab = vocab;
    this.stoi = new Map();
    for (let i = 0; i < vocab.length; i++) {
      this.stoi.set(vocab[i], i);
    }
  }

  get vocabSize(): number {
    return this.vocab.length;
  }

  static fromText(text: string): CharTokenizer {
    const chars = new Set<string>();
    for (const ch of text) {
      chars.add(ch);
    }
    // Always include newline and space so formatting & generation stay smooth
    chars.add(" ");
    chars.add("\n");
    const sorted = Array.from(chars).sort((a, b) =>
      a < b ? -1 : a > b ? 1 : 0
    );
    return new CharTokenizer(sorted);
  }

  encode(text: string): number[] {
    const ids: number[] = [];
    for (const ch of text) {
      const id = this.stoi.get(ch);
      if (id !== undefined) {
        ids.push(id);
      }
    }
    return ids;
  }

  encodeWithUnknown(text: string): { ids: number[]; skipped: string[] } {
    const ids: number[] = [];
    const skippedSet = new Set<string>();
    for (const ch of text) {
      const id = this.stoi.get(ch);
      if (id !== undefined) {
        ids.push(id);
      } else {
        skippedSet.add(ch);
      }
    }
    return { ids, skipped: Array.from(skippedSet) };
  }

  decode(ids: number[]): string {
    let out = "";
    for (let i = 0; i < ids.length; i++) {
      const token = this.vocab[ids[i]];
      if (token !== undefined) out += token;
    }
    return out;
  }

  displayToken(token: string): string {
    if (token === "\n") return "↵";
    if (token === "\t") return "⇥";
    if (token === " ") return "␣";
    return token;
  }
}
