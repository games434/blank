/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import { useEffect, useMemo, useRef, useState, type KeyboardEvent } from "react";
import {
  ArrowUp,
  Moon,
  Plus,
  RotateCcw,
  SlidersHorizontal,
  Square,
  Sun,
  X,
} from "lucide-react";
import { TinyGPT } from "./llm/transformer";
import { NeuralIntentEncoder } from "./llm/encoder";
import type {
  ChatTurn,
  GenerationOptions,
  SerializedModel,
  TokenProb,
} from "./llm/types";
import { LossChart } from "./components/LossChart";

const MODEL_URL = `${import.meta.env.BASE_URL}model/yeobaek_model.json`;
const MIN_ENCODER_CONFIDENCE = 0.25;

const SUGGESTED_PROMPTS = [
  "llm은 어떤 것인가",
  "넌 누구야?",
  "api 써?",
  "배고픈데 뭐 먹지",
  "공부 집중이 안 돼",
  "힘들어",
];

export default function App() {
  const [theme, setTheme] = useState<"light" | "dark">(() => {
    try {
      const saved = localStorage.getItem("yeobaek:theme");
      if (saved === "dark" || saved === "light") return saved;
      return window.matchMedia("(prefers-color-scheme: dark)").matches
        ? "dark"
        : "light";
    } catch {
      return "light";
    }
  });

  const [model, setModel] = useState<TinyGPT | null>(null);
  const [encoder, setEncoder] = useState<NeuralIntentEncoder | null>(null);
  const [modelMeta, setModelMeta] = useState<{
    name: string;
    step: number;
    finalLoss: number | null;
    vocabSize: number;
    nLayer: number;
    nHead: number;
    nEmbd: number;
    blockSize: number;
    intentCount: number;
    encoderValAcc: number | null;
    encoderLoss: number | null;
  } | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);

  const [turns, setTurns] = useState<ChatTurn[]>([]);
  const [input, setInput] = useState("");
  const [isGenerating, setIsGenerating] = useState(false);
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [promptMode, setPromptMode] = useState<"qa" | "raw">("qa");
  const [genOpts, setGenOpts] = useState<GenerationOptions>({
    maxNewTokens: 120,
    temperature: 0.25,
    topK: 5,
    topP: 0.85,
  });
  const [liveTopProbs, setLiveTopProbs] = useState<TokenProb[]>([]);
  const [skippedChars, setSkippedChars] = useState<string[]>([]);

  const stopFlagRef = useRef(false);
  const scrollRef = useRef<HTMLDivElement | null>(null);
  const inputRef = useRef<HTMLTextAreaElement | null>(null);

  useEffect(() => {
    const root = document.documentElement;
    if (theme === "dark") {
      root.classList.add("dark");
    } else {
      root.classList.remove("dark");
    }
    try {
      localStorage.setItem("yeobaek:theme", theme);
    } catch {
      // Ignore
    }
  }, [theme]);

  // Auto-load the pre-trained bundled hybrid model (NeuralIntentEncoder + TinyGPT)
  useEffect(() => {
    let cancelled = false;
    void (async () => {
      try {
        const res = await fetch(MODEL_URL, { cache: "no-store" });
        if (!res.ok) {
          throw new Error(`모델 파일을 불러오지 못했습니다 (${res.status})`);
        }
        const data = (await res.json()) as SerializedModel;
        const gpt = TinyGPT.deserialize(data);
        const enc = data.encoder
          ? NeuralIntentEncoder.deserialize(data.encoder)
          : null;
        if (cancelled) return;
        setModel(gpt);
        setEncoder(enc);
        setModelMeta({
          name: data.name || "여백 v2",
          step: data.step,
          finalLoss: data.finalLoss,
          vocabSize: data.config.vocabSize,
          nLayer: data.config.nLayer,
          nHead: data.config.nHead,
          nEmbd: data.config.nEmbd,
          blockSize: data.config.blockSize,
          intentCount: enc ? enc.intents.length : 0,
          encoderValAcc: enc ? enc.valAcc : null,
          encoderLoss: enc ? enc.finalLoss : null,
        });
      } catch (err) {
        if (!cancelled) {
          setLoadError(
            err instanceof Error
              ? err.message
              : "학습된 모델을 불러오는 중 오류가 발생했습니다."
          );
        }
      }
    })();
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    if (scrollRef.current) {
      scrollRef.current.scrollTop = scrollRef.current.scrollHeight;
    }
  }, [turns]);

  useEffect(() => {
    const el = inputRef.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 180)}px`;
  }, [input]);

  // Live next-token probabilities preview (in raw mode, inspect exact typed prompt; in qa mode, inspect matched canonical prompt)
  useEffect(() => {
    if (!model || isGenerating) return;
    const raw = input.trim();
    if (!raw) {
      setSkippedChars([]);
      return;
    }

    if (promptMode === "raw") {
      const { ids, skipped } = model.tokenizer.encodeWithUnknown(raw);
      setSkippedChars(skipped);
      if (ids.length > 0) {
        setLiveTopProbs(model.predictNextTokenProbs(ids, genOpts.temperature, 7));
      }
    } else {
      setSkippedChars([]);
      const top = encoder?.predict(raw, 1)[0];
      const targetPrompt =
        top && top.prob >= MIN_ENCODER_CONFIDENCE
          ? top.canonicalPrompt
          : `질문: ${raw}\n답변: `;
      const ids = model.tokenizer.encode(targetPrompt);
      if (ids.length > 0) {
        setLiveTopProbs(model.predictNextTokenProbs(ids, genOpts.temperature, 7));
      }
    }
  }, [input, promptMode, genOpts.temperature, model, encoder, isGenerating]);

  const paramCount = useMemo(() => {
    const gptCount = model ? model.getParamCount() : 0;
    const encCount = encoder
      ? encoder.w1.length + encoder.b1.length + encoder.w2.length + encoder.b2.length
      : 0;
    return { gptCount, encCount, total: gptCount + encCount };
  }, [model, encoder]);

  const handleStop = () => {
    stopFlagRef.current = true;
  };

  const handleNewChat = () => {
    stopFlagRef.current = true;
    setIsGenerating(false);
    setTurns([]);
    setInput("");
    setLiveTopProbs([]);
    setSkippedChars([]);
    inputRef.current?.focus();
  };

  const sendPrompt = (rawText: string) => {
    if (!model || isGenerating) return;
    const trimmed = rawText.trim();
    if (!trimmed) return;

    const userTurn: ChatTurn = {
      id: `${Date.now()}-u`,
      role: "user",
      text: trimmed,
      createdAt: Date.now(),
    };
    const assistantId = `${Date.now()}-a`;

    // Stage 1: Neural intent encoder understands Korean paraphrases, slang, lowercase, and typos
    let decoderPrompt = trimmed;
    let matchedLabel: string | undefined;
    let matchedProb: number | undefined;

    if (promptMode === "qa" && encoder) {
      const top = encoder.predict(trimmed, 1)[0];
      if (!top || top.prob < MIN_ENCODER_CONFIDENCE) {
        const fallbackTurn: ChatTurn = {
          id: assistantId,
          role: "assistant",
          text: "아직 학습 범위 밖의 질문이라 정확히 답하기 어려워요. LLM·AI·트랜스포머·코딩·공부·습관·일상 대화에 대해 물어보시거나, 아래 '이어쓰기' 모드에서 직접 토큰 생성을 시험해 보세요.",
          matchedIntent: top?.label,
          confidence: top?.prob,
          createdAt: Date.now(),
        };
        setTurns((prev) => [...prev, userTurn, fallbackTurn]);
        setInput("");
        setSkippedChars([]);
        return;
      }
      decoderPrompt = top.canonicalPrompt;
      matchedLabel = top.label;
      matchedProb = top.prob;
    } else if (promptMode === "qa") {
      decoderPrompt = `질문: ${trimmed}\n답변: `;
    }

    const promptIds = model.tokenizer.encode(decoderPrompt);
    if (promptIds.length === 0) {
      return;
    }

    const assistantTurn: ChatTurn = {
      id: assistantId,
      role: "assistant",
      text: "",
      matchedIntent: matchedLabel,
      confidence: matchedProb,
      createdAt: Date.now(),
    };

    setTurns((prev) => [...prev, userTurn, assistantTurn]);
    setInput("");
    setSkippedChars([]);
    setIsGenerating(true);
    stopFlagRef.current = false;

    // Stage 2: TinyGPT autoregressive Transformer decoding token-by-token
    const contextIds = [...promptIds];
    let generated = "";
    let tokensCount = 0;
    const startTime = performance.now();
    const maxTokens = Math.max(8, Math.min(320, genOpts.maxNewTokens));

    const stepLoop = () => {
      if (stopFlagRef.current || tokensCount >= maxTokens) {
        const elapsedMs = Math.round(performance.now() - startTime);
        setTurns((prev) =>
          prev.map((t) =>
            t.id === assistantId
              ? { ...t, generatedTokens: tokensCount, elapsedMs }
              : t
          )
        );
        setIsGenerating(false);
        return;
      }

      let shouldStop = false;
      let latestProbs: TokenProb[] = [];

      for (let i = 0; i < 2 && tokensCount < maxTokens; i++) {
        const { id, topProbs } = model.sampleNextToken(contextIds, genOpts);
        latestProbs = topProbs;
        contextIds.push(id);
        const piece = model.tokenizer.vocab[id] ?? "";
        generated += piece;
        tokensCount += 1;

        if (promptMode === "qa") {
          if (
            generated.includes("\n\n") ||
            generated.includes("\n질문:") ||
            generated.endsWith("\n")
          ) {
            generated = generated
              .replace(/\n\n[\s\S]*$/, "")
              .replace(/\n질문:[\s\S]*$/, "")
              .trimEnd();
            shouldStop = true;
            break;
          }
        }
      }

      setLiveTopProbs(latestProbs);
      setTurns((prev) =>
        prev.map((t) =>
          t.id === assistantId
            ? { ...t, text: generated, generatedTokens: tokensCount }
            : t
        )
      );

      if (shouldStop || stopFlagRef.current || tokensCount >= maxTokens) {
        const elapsedMs = Math.round(performance.now() - startTime);
        setTurns((prev) =>
          prev.map((t) =>
            t.id === assistantId
              ? { ...t, text: generated, generatedTokens: tokensCount, elapsedMs }
              : t
          )
        );
        setIsGenerating(false);
      } else {
        window.setTimeout(stepLoop, 20);
      }
    };

    window.setTimeout(stepLoop, 16);
  };

  const handleKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.nativeEvent.isComposing || e.keyCode === 229) return;
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      sendPrompt(input);
    }
  };

  return (
    <div className="flex h-dvh w-full flex-col overflow-hidden bg-zinc-50 text-zinc-900 dark:bg-[#111113] dark:text-zinc-100">
      {/* Top Bar */}
      <header className="flex h-14 items-center justify-between gap-4 border-b border-zinc-200/80 bg-zinc-50/90 px-4 backdrop-blur-sm dark:border-zinc-800/80 dark:bg-[#111113]/90 md:px-6 shrink-0">
        <button
          type="button"
          onClick={handleNewChat}
          className="text-[1.0625rem] font-semibold tracking-tight text-zinc-900 dark:text-zinc-100 whitespace-nowrap shrink-0"
        >
          여백
        </button>

        <div className="flex items-center gap-1.5 shrink-0">
          {turns.length > 0 && (
            <button
              type="button"
              onClick={handleNewChat}
              className="inline-flex h-8 items-center gap-1.5 rounded-lg px-2.5 text-xs font-medium text-zinc-600 transition-colors hover:bg-zinc-200/70 hover:text-zinc-900 dark:text-zinc-400 dark:hover:bg-zinc-800 dark:hover:text-zinc-100 whitespace-nowrap shrink-0"
            >
              <Plus className="h-3.5 w-3.5" />
              <span>새 대화</span>
            </button>
          )}
          <button
            type="button"
            onClick={() => setDrawerOpen((prev) => !prev)}
            className={`inline-flex h-8 items-center gap-1.5 rounded-lg px-2.5 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
              drawerOpen
                ? "bg-zinc-200/80 text-zinc-900 dark:bg-zinc-800 dark:text-zinc-100"
                : "text-zinc-600 hover:bg-zinc-200/70 hover:text-zinc-900 dark:text-zinc-400 dark:hover:bg-zinc-800 dark:hover:text-zinc-100"
            }`}
            aria-label="모델 정보 및 설정"
          >
            <SlidersHorizontal className="h-3.5 w-3.5" />
            <span>모델 정보</span>
          </button>
          <button
            type="button"
            onClick={() => setTheme((t) => (t === "dark" ? "light" : "dark"))}
            className="inline-flex h-8 w-8 items-center justify-center rounded-lg text-zinc-500 transition-colors hover:bg-zinc-200/70 hover:text-zinc-900 dark:text-zinc-400 dark:hover:bg-zinc-800 dark:hover:text-zinc-100 shrink-0"
            aria-label={theme === "dark" ? "라이트 모드" : "다크 모드"}
            title={theme === "dark" ? "라이트 모드" : "다크 모드"}
          >
            {theme === "dark" ? (
              <Sun className="h-4 w-4" />
            ) : (
              <Moon className="h-4 w-4" />
            )}
          </button>
        </div>
      </header>

      <div className="flex min-h-0 flex-1 overflow-hidden">
        <div className="flex min-w-0 flex-1 flex-col">
          <main
            ref={scrollRef}
            className="custom-scrollbar flex-1 overflow-y-auto px-4 md:px-6"
          >
            {loadError ? (
              <div className="mx-auto flex h-full max-w-md flex-col items-center justify-center text-center">
                <p className="text-sm font-medium text-red-600 dark:text-red-400">
                  {loadError}
                </p>
                <p className="mt-2 text-xs text-zinc-500 dark:text-zinc-400">
                  개발 환경에서 <span className="font-mono">npm run train</span>을 실행해 모델 가중치를 생성해 주세요.
                </p>
              </div>
            ) : !model ? (
              <div className="mx-auto flex h-full max-w-md flex-col items-center justify-center text-center text-sm text-zinc-500 dark:text-zinc-400">
                학습된 모델을 불러오고 있습니다...
              </div>
            ) : turns.length === 0 ? (
              <div className="mx-auto flex h-full w-full max-w-2xl flex-col items-center justify-center py-12 text-center">
                <h1 className="text-[clamp(1.75rem,3.2vw,2.35rem)] font-semibold tracking-tight text-zinc-900 dark:text-zinc-100 [text-wrap:balance]">
                  무엇이든 편하게 물어보세요
                </h1>
                <p className="mt-2.5 text-sm text-zinc-500 dark:text-zinc-400">
                  외부 API 없이 처음부터 직접 학습한 한국어 LLM이 브라우저에서 바로 답합니다.
                </p>

                <div className="mt-8 flex max-w-xl flex-wrap justify-center gap-2">
                  {SUGGESTED_PROMPTS.map((q) => (
                    <button
                      key={q}
                      type="button"
                      onClick={() => sendPrompt(q)}
                      className="rounded-xl border border-zinc-200 bg-white px-3.5 py-2 text-sm text-zinc-700 transition-colors hover:border-zinc-400 hover:text-zinc-950 dark:border-zinc-800 dark:bg-[#17171b] dark:text-zinc-300 dark:hover:border-zinc-600 dark:hover:text-zinc-100 whitespace-nowrap"
                    >
                      {q}
                    </button>
                  ))}
                </div>
              </div>
            ) : (
              <div className="mx-auto w-full max-w-3xl space-y-7 py-7 md:py-9">
                {turns.map((turn, idx) => {
                  const isLastStreaming =
                    isGenerating && idx === turns.length - 1;
                  if (turn.role === "user") {
                    return (
                      <div key={turn.id} className="flex flex-col items-end">
                        <div className="max-w-[82%] rounded-2xl bg-zinc-200/80 px-4 py-2.5 text-[0.96875rem] leading-[1.68] text-zinc-900 whitespace-pre-wrap break-words dark:bg-zinc-800 dark:text-zinc-100">
                          {turn.text}
                        </div>
                      </div>
                    );
                  }
                  return (
                    <div key={turn.id} className="flex flex-col items-start">
                      <div className="max-w-[92%] text-[0.96875rem] leading-[1.75] text-zinc-900 whitespace-pre-wrap break-words dark:text-zinc-100">
                        {turn.text}
                        {isLastStreaming && (
                          <span
                            className="streaming-cursor"
                            aria-label="응답 생성 중"
                          />
                        )}
                      </div>
                      {!isLastStreaming &&
                        (turn.generatedTokens !== undefined ||
                          turn.matchedIntent) && (
                          <div className="mt-1.5 flex flex-wrap items-center gap-x-1.5 text-[11px] text-zinc-400 tabular-nums">
                            {turn.matchedIntent && (
                              <span>{turn.matchedIntent}</span>
                            )}
                            {turn.confidence !== undefined && (
                              <span>
                                · 신뢰도 {Math.round(turn.confidence * 100)}%
                              </span>
                            )}
                            {turn.generatedTokens !== undefined && (
                              <span>· {turn.generatedTokens} tokens</span>
                            )}
                            {turn.elapsedMs !== undefined && (
                              <span>· {turn.elapsedMs}ms</span>
                            )}
                          </div>
                        )}
                    </div>
                  );
                })}
              </div>
            )}
          </main>

          {/* Bottom Composer */}
          <div className="mx-auto w-full max-w-3xl px-4 pb-4 pt-2 md:px-6 shrink-0">
            {promptMode === "raw" && skippedChars.length > 0 && (
              <div className="mb-2 rounded-lg border border-amber-200 bg-amber-50 px-3 py-1.5 text-[11px] text-amber-800 dark:border-amber-900/60 dark:bg-amber-950/40 dark:text-amber-300">
                이어쓰기 어휘에 없는 문자: <span className="font-mono">{skippedChars.join(" ")}</span>
              </div>
            )}

            <div className="rounded-2xl border border-zinc-200 bg-white focus-within:border-zinc-400 dark:border-zinc-800 dark:bg-[#19191d] dark:focus-within:border-zinc-600">
              <textarea
                ref={inputRef}
                value={input}
                onChange={(e) => setInput(e.target.value)}
                onKeyDown={handleKeyDown}
                rows={1}
                disabled={!model}
                placeholder={
                  promptMode === "qa"
                    ? "메시지를 입력하세요..."
                    : "이어 쓸 시작 문장을 입력하세요..."
                }
                className="custom-scrollbar block max-h-[180px] min-h-[50px] w-full resize-none bg-transparent px-4 pt-3.5 pb-2 text-[0.96875rem] leading-relaxed text-zinc-900 placeholder:text-zinc-400 focus:outline-none disabled:opacity-50 dark:text-zinc-100 dark:placeholder:text-zinc-500"
              />
              <div className="flex items-center justify-between gap-2 px-3 pb-2.5 pt-0.5">
                <div className="inline-flex rounded-lg bg-zinc-100 p-0.5 text-xs dark:bg-zinc-800">
                  <button
                    type="button"
                    onClick={() => setPromptMode("qa")}
                    className={`rounded-md px-2.5 py-1 font-medium transition-colors whitespace-nowrap ${
                      promptMode === "qa"
                        ? "bg-white text-zinc-900 shadow-sm dark:bg-zinc-900 dark:text-zinc-100"
                        : "text-zinc-500 hover:text-zinc-800 dark:text-zinc-400 dark:hover:text-zinc-200"
                    }`}
                  >
                    질문/답변
                  </button>
                  <button
                    type="button"
                    onClick={() => setPromptMode("raw")}
                    className={`rounded-md px-2.5 py-1 font-medium transition-colors whitespace-nowrap ${
                      promptMode === "raw"
                        ? "bg-white text-zinc-900 shadow-sm dark:bg-zinc-900 dark:text-zinc-100"
                        : "text-zinc-500 hover:text-zinc-800 dark:text-zinc-400 dark:hover:text-zinc-200"
                    }`}
                  >
                    이어쓰기
                  </button>
                </div>

                {isGenerating ? (
                  <button
                    type="button"
                    onClick={handleStop}
                    className="inline-flex h-8 items-center gap-1.5 rounded-lg bg-zinc-900 px-3 text-xs font-medium text-white hover:bg-zinc-800 dark:bg-zinc-100 dark:text-zinc-900 dark:hover:bg-zinc-200 whitespace-nowrap"
                  >
                    <Square className="h-3 w-3 fill-current" />
                    <span>중지</span>
                  </button>
                ) : (
                  <button
                    type="button"
                    disabled={!model || !input.trim()}
                    onClick={() => sendPrompt(input)}
                    className="inline-flex h-8 w-8 items-center justify-center rounded-lg bg-zinc-900 text-white hover:bg-zinc-800 disabled:bg-zinc-200 disabled:text-zinc-400 dark:bg-zinc-100 dark:text-zinc-900 dark:hover:bg-zinc-200 dark:disabled:bg-zinc-800 dark:disabled:text-zinc-600"
                    aria-label="전송"
                  >
                    <ArrowUp className="h-4 w-4" />
                  </button>
                )}
              </div>
            </div>

            {modelMeta && (
              <p className="mt-2 text-center text-[11px] text-zinc-400 tabular-nums dark:text-zinc-500">
                {modelMeta.name} · 파라미터 {paramCount.total.toLocaleString()}개 · 외부 API 없음
              </p>
            )}
          </div>
        </div>

        {/* Optional Model Info & Sampling Drawer */}
        {drawerOpen && (
          <>
            <div
              className="fixed inset-0 z-30 bg-black/25 lg:hidden"
              onClick={() => setDrawerOpen(false)}
              aria-hidden="true"
            />
            <aside
              className="fixed inset-y-0 right-0 z-40 flex w-[310px] flex-col border-l border-zinc-200 bg-white dark:border-zinc-800 dark:bg-[#151518] lg:static lg:z-auto shrink-0"
              aria-label="모델 정보 및 설정"
            >
              <div className="flex h-14 items-center justify-between border-b border-zinc-200 px-4 dark:border-zinc-800 shrink-0">
                <h2 className="text-sm font-semibold text-zinc-900 dark:text-zinc-100">
                  모델 정보 및 설정
                </h2>
                <button
                  type="button"
                  onClick={() => setDrawerOpen(false)}
                  className="rounded-lg p-1.5 text-zinc-500 hover:bg-zinc-100 hover:text-zinc-900 dark:text-zinc-400 dark:hover:bg-zinc-800 dark:hover:text-zinc-100"
                  aria-label="닫기"
                >
                  <X className="h-4 w-4" />
                </button>
              </div>

              <div className="custom-scrollbar flex-1 space-y-5 overflow-y-auto p-4">
                {modelMeta && (
                  <div className="space-y-3">
                    <div className="grid grid-cols-2 gap-3 rounded-xl border border-zinc-200 bg-zinc-50 p-3 text-xs dark:border-zinc-800 dark:bg-zinc-900/60 tabular-nums">
                      <div>
                        <div className="text-[11px] text-zinc-500 dark:text-zinc-400">
                          총 파라미터
                        </div>
                        <div className="mt-0.5 font-mono font-semibold text-zinc-900 dark:text-zinc-100">
                          {paramCount.total.toLocaleString()}
                        </div>
                      </div>
                      <div>
                        <div className="text-[11px] text-zinc-500 dark:text-zinc-400">
                          디코더 Loss
                        </div>
                        <div className="mt-0.5 font-mono font-semibold text-zinc-900 dark:text-zinc-100">
                          {modelMeta.finalLoss !== null
                            ? modelMeta.finalLoss.toFixed(4)
                            : "—"}
                        </div>
                      </div>
                      <div>
                        <div className="text-[11px] text-zinc-500 dark:text-zinc-400">
                          GPT 구조
                        </div>
                        <div className="mt-0.5 font-mono font-semibold text-zinc-900 dark:text-zinc-100">
                          L{modelMeta.nLayer}/H{modelMeta.nHead}/D{modelMeta.nEmbd}/T{modelMeta.blockSize}
                        </div>
                      </div>
                      <div>
                        <div className="text-[11px] text-zinc-500 dark:text-zinc-400">
                          학습 스텝
                        </div>
                        <div className="mt-0.5 font-mono font-semibold text-zinc-900 dark:text-zinc-100">
                          {modelMeta.step.toLocaleString()}
                        </div>
                      </div>
                      {modelMeta.intentCount > 0 && (
                        <>
                          <div>
                            <div className="text-[11px] text-zinc-500 dark:text-zinc-400">
                              인코더 주제 수
                            </div>
                            <div className="mt-0.5 font-mono font-semibold text-zinc-900 dark:text-zinc-100">
                              {modelMeta.intentCount}개
                            </div>
                          </div>
                          <div>
                            <div className="text-[11px] text-zinc-500 dark:text-zinc-400">
                              인코더 Loss
                            </div>
                            <div className="mt-0.5 font-mono font-semibold text-zinc-900 dark:text-zinc-100">
                              {modelMeta.encoderLoss !== null
                                ? modelMeta.encoderLoss.toFixed(4)
                                : "—"}
                            </div>
                          </div>
                        </>
                      )}
                    </div>

                    {model && model.lossHistory.length > 0 && (
                      <LossChart data={model.lossHistory} height={155} />
                    )}
                  </div>
                )}

                {/* Sampling controls */}
                <div className="space-y-3 border-t border-zinc-200 pt-4 dark:border-zinc-800">
                  <div className="text-xs font-semibold text-zinc-900 dark:text-zinc-100">
                    생성 샘플링
                  </div>

                  <div>
                    <div className="mb-1 flex justify-between text-xs">
                      <span className="text-zinc-600 dark:text-zinc-400">
                        Temperature
                      </span>
                      <span className="font-mono tabular-nums text-zinc-900 dark:text-zinc-100">
                        {genOpts.temperature.toFixed(2)}
                      </span>
                    </div>
                    <input
                      type="range"
                      min={0.1}
                      max={1.5}
                      step={0.05}
                      value={genOpts.temperature}
                      onChange={(e) =>
                        setGenOpts((p) => ({
                          ...p,
                          temperature: Number(e.target.value),
                        }))
                      }
                      className="w-full accent-zinc-900 dark:accent-zinc-100"
                    />
                  </div>

                  <div>
                    <div className="mb-1 flex justify-between text-xs">
                      <span className="text-zinc-600 dark:text-zinc-400">
                        Top-K
                      </span>
                      <span className="font-mono tabular-nums text-zinc-900 dark:text-zinc-100">
                        {genOpts.topK}
                      </span>
                    </div>
                    <input
                      type="range"
                      min={1}
                      max={50}
                      step={1}
                      value={genOpts.topK}
                      onChange={(e) =>
                        setGenOpts((p) => ({
                          ...p,
                          topK: Number(e.target.value),
                        }))
                      }
                      className="w-full accent-zinc-900 dark:accent-zinc-100"
                    />
                  </div>

                  <div>
                    <div className="mb-1 flex justify-between text-xs">
                      <span className="text-zinc-600 dark:text-zinc-400">
                        Top-P
                      </span>
                      <span className="font-mono tabular-nums text-zinc-900 dark:text-zinc-100">
                        {genOpts.topP.toFixed(2)}
                      </span>
                    </div>
                    <input
                      type="range"
                      min={0.1}
                      max={1}
                      step={0.02}
                      value={genOpts.topP}
                      onChange={(e) =>
                        setGenOpts((p) => ({
                          ...p,
                          topP: Number(e.target.value),
                        }))
                      }
                      className="w-full accent-zinc-900 dark:accent-zinc-100"
                    />
                  </div>

                  <div>
                    <div className="mb-1 flex justify-between text-xs">
                      <span className="text-zinc-600 dark:text-zinc-400">
                        최대 생성 토큰
                      </span>
                      <span className="font-mono tabular-nums text-zinc-900 dark:text-zinc-100">
                        {genOpts.maxNewTokens}
                      </span>
                    </div>
                    <input
                      type="range"
                      min={20}
                      max={280}
                      step={10}
                      value={genOpts.maxNewTokens}
                      onChange={(e) =>
                        setGenOpts((p) => ({
                          ...p,
                          maxNewTokens: Number(e.target.value),
                        }))
                      }
                      className="w-full accent-zinc-900 dark:accent-zinc-100"
                    />
                  </div>

                  <button
                    type="button"
                    onClick={() =>
                      setGenOpts({
                        maxNewTokens: 120,
                        temperature: 0.25,
                        topK: 5,
                        topP: 0.85,
                      })
                    }
                    className="inline-flex items-center gap-1 text-[11px] text-zinc-500 hover:text-zinc-800 dark:text-zinc-400 dark:hover:text-zinc-200"
                  >
                    <RotateCcw className="h-3 w-3" />
                    <span>기본값 복원</span>
                  </button>
                </div>

                {/* Live next-token softmax distribution */}
                {model && (
                  <div className="border-t border-zinc-200 pt-4 dark:border-zinc-800">
                    <div className="mb-2.5 text-xs font-semibold text-zinc-900 dark:text-zinc-100">
                      다음 토큰 확률 분포
                    </div>
                    {liveTopProbs.length === 0 ? (
                      <p className="text-xs leading-relaxed text-zinc-400 dark:text-zinc-500">
                        질문을 입력하면 다음 글자 후보의 실제 확률 분포가 표시됩니다.
                      </p>
                    ) : (
                      <div className="space-y-2">
                        {liveTopProbs.map((item) => {
                          const pct = item.prob * 100;
                          return (
                            <div key={item.id} className="space-y-0.5">
                              <div className="flex items-center justify-between text-xs">
                                <span className="font-mono font-medium text-zinc-800 dark:text-zinc-200">
                                  {model.tokenizer.displayToken(item.token)}
                                </span>
                                <span className="font-mono tabular-nums text-[11px] text-zinc-500 dark:text-zinc-400">
                                  {pct.toFixed(1)}%
                                </span>
                              </div>
                              <div className="h-1.5 w-full overflow-hidden rounded-full bg-zinc-100 dark:bg-zinc-800">
                                <div
                                  className="h-full rounded-full bg-blue-600 transition-[width] duration-150 dark:bg-blue-400"
                                  style={{
                                    width: `${Math.max(1.5, Math.min(100, pct))}%`,
                                  }}
                                />
                              </div>
                            </div>
                          );
                        })}
                      </div>
                    )}
                  </div>
                )}
              </div>
            </aside>
          </>
        )}
      </div>
    </div>
  );
}
