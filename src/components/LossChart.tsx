import type { LossPoint } from "../llm/types";

interface LossChartProps {
  data: LossPoint[];
  height?: number;
}

export function LossChart({ data, height = 190 }: LossChartProps) {
  if (data.length === 0) {
    return (
      <div
        style={{ height }}
        className="flex items-center justify-center rounded-xl border border-dashed border-zinc-200 bg-zinc-50/70 text-xs text-zinc-400 dark:border-zinc-800 dark:bg-zinc-900/40 dark:text-zinc-500"
      >
        학습을 시작하면 실시간 손실(Loss) 그래프가 여기에 표시됩니다.
      </div>
    );
  }

  const width = 560;
  const padL = 42;
  const padR = 16;
  const padT = 16;
  const padB = 28;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  const allValues = data.flatMap((d) =>
    d.valLoss !== undefined ? [d.trainLoss, d.valLoss] : [d.trainLoss]
  );
  const minVal = Math.max(0, Math.min(...allValues) * 0.9);
  const maxVal = Math.max(minVal + 0.1, Math.max(...allValues) * 1.06);
  const minStep = data[0].step;
  const maxStep = Math.max(minStep + 1, data[data.length - 1].step);

  const sx = (step: number) => padL + ((step - minStep) / (maxStep - minStep)) * plotW;
  const sy = (val: number) => padT + (1 - (val - minVal) / (maxVal - minVal)) * plotH;

  const trainPath = data
    .map((d, i) => `${i === 0 ? "M" : "L"}${sx(d.step).toFixed(1)},${sy(d.trainLoss).toFixed(1)}`)
    .join(" ");

  const valPoints = data.filter((d) => d.valLoss !== undefined);
  const valPath = valPoints
    .map((d, i) => `${i === 0 ? "M" : "L"}${sx(d.step).toFixed(1)},${sy(d.valLoss!).toFixed(1)}`)
    .join(" ");

  const yTicks = [minVal, (minVal + maxVal) / 2, maxVal];

  return (
    <div className="w-full rounded-xl border border-zinc-200 bg-white p-3 dark:border-zinc-800 dark:bg-[#16161a]">
      <div className="mb-1 flex items-center justify-between px-1 text-[11px] text-zinc-500 dark:text-zinc-400">
        <span>Cross-Entropy Loss</span>
        <div className="flex items-center gap-3">
          <span className="inline-flex items-center gap-1.5">
            <span className="h-0.5 w-3 bg-blue-600 dark:bg-blue-400" />
            <span>Train</span>
          </span>
          {valPoints.length > 0 && (
            <span className="inline-flex items-center gap-1.5">
              <span className="h-0.5 w-3 border-t border-dashed border-zinc-400" />
              <span>Val</span>
            </span>
          )}
        </div>
      </div>

      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="w-full h-auto overflow-visible"
        role="img"
        aria-label="학습 손실 그래프"
      >
        {yTicks.map((t, idx) => (
          <g key={idx}>
            <line
              x1={padL}
              y1={sy(t)}
              x2={width - padR}
              y2={sy(t)}
              className="stroke-zinc-200 dark:stroke-zinc-800"
              strokeWidth="1"
            />
            <text
              x={padL - 8}
              y={sy(t) + 3.5}
              textAnchor="end"
              className="fill-zinc-400 dark:fill-zinc-500 text-[10px] font-mono tabular-nums"
            >
              {t.toFixed(2)}
            </text>
          </g>
        ))}

        <text
          x={padL}
          y={height - 6}
          textAnchor="start"
          className="fill-zinc-400 dark:fill-zinc-500 text-[10px] font-mono tabular-nums"
        >
          Step {minStep}
        </text>
        <text
          x={width - padR}
          y={height - 6}
          textAnchor="end"
          className="fill-zinc-400 dark:fill-zinc-500 text-[10px] font-mono tabular-nums"
        >
          Step {maxStep}
        </text>

        {valPoints.length > 1 && (
          <path
            d={valPath}
            fill="none"
            className="stroke-zinc-400 dark:stroke-zinc-500"
            strokeWidth="1.5"
            strokeDasharray="4 4"
          />
        )}

        <path
          d={trainPath}
          fill="none"
          className="stroke-blue-600 dark:stroke-blue-400"
          strokeWidth="2"
          strokeLinecap="round"
          strokeLinejoin="round"
        />

        {data.length === 1 && (
          <circle
            cx={sx(data[0].step)}
            cy={sy(data[0].trainLoss)}
            r="3"
            className="fill-blue-600 dark:fill-blue-400"
          />
        )}
      </svg>
    </div>
  );
}
