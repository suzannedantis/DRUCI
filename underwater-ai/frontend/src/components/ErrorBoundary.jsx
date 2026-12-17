import React from "react";

export default class ErrorBoundary extends React.Component {
  constructor(props) {
    super(props);
    this.state = { hasError: false, message: "" };
  }

  static getDerivedStateFromError(error) {
    return { hasError: true, message: error?.message || "Unexpected rendering error" };
  }

  componentDidCatch(error, info) {
    console.error("Underwater AI UI Error:", error, info);
  }

  render() {
    if (this.state.hasError) {
      return (
        <div className="min-h-screen bg-[#04141F] text-slate-100 flex items-center justify-center p-6">
          <div className="max-w-md w-full rounded-3xl bg-[#051A28] border border-cyan-500/30 p-7 text-center shadow-2xl">
            <p className="font-mono text-xs uppercase tracking-widest text-orange-300 mb-2">
              Diagnostic Recovery
            </p>
            <h1 className="font-serif text-2xl text-white mb-2">
              Surface stream interrupted
            </h1>
            <p className="text-xs text-slate-300 mb-5 leading-relaxed">
              {this.state.message}
            </p>
            <button
              type="button"
              onClick={() => window.location.reload()}
              className="px-5 py-2.5 rounded-xl bg-cyan-400 text-[#04141F] font-semibold text-sm hover:brightness-110 transition-all"
            >
              Reload Application
            </button>
          </div>
        </div>
      );
    }
    return this.props.children;
  }
}
