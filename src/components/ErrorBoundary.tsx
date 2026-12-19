import { Component, type ErrorInfo, type ReactNode } from "react";

interface Props {
  children: ReactNode;
}

interface State {
  error: Error | null;
}

export class ErrorBoundary extends Component<Props, State> {
  state: State = { error: null };

  static getDerivedStateFromError(error: Error): State {
    return { error };
  }

  componentDidCatch(error: Error, info: ErrorInfo) {
    console.error("App render error:", error, info);
  }

  render() {
    if (this.state.error) {
      return (
        <div className="flex min-h-dvh w-full items-center justify-center bg-zinc-50 px-6 text-zinc-900 dark:bg-[#111113] dark:text-zinc-100">
          <div className="max-w-md space-y-3 text-center">
            <h1 className="text-lg font-semibold">화면을 불러오지 못했습니다</h1>
            <p className="text-sm text-zinc-500 dark:text-zinc-400 break-words">
              {this.state.error.message || "알 수 없는 렌더링 오류가 발생했습니다."}
            </p>
            <button
              type="button"
              onClick={() => window.location.reload()}
              className="mt-2 inline-flex h-9 items-center justify-center rounded-lg bg-zinc-900 px-4 text-sm font-medium text-white hover:bg-zinc-800 dark:bg-zinc-100 dark:text-zinc-900 dark:hover:bg-zinc-200"
            >
              새로고침
            </button>
          </div>
        </div>
      );
    }
    return this.props.children;
  }
}
