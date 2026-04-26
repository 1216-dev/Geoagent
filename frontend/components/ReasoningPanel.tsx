"use client";
export default function ReasoningPanel({ steps }: any) {
  return (
    <div className="p-4 bg-gray-900 border border-gray-700 rounded-lg shadow-lg text-white overflow-y-auto h-full">
      <h3 className="font-bold text-xs tracking-widest text-indigo-400 mb-4 border-b border-gray-800 pb-3 font-mono uppercase">
        Execution Trace
      </h3>
      {steps && steps.length > 0 ? (
        <div className="space-y-4 font-mono text-sm">
          {steps.map((s: string, i: number) => (
            <div key={i} className="flex gap-3 text-gray-300 items-start">
              <span className="text-gray-600">{(i+1).toString().padStart(2, '0')}</span>
              <span className="text-indigo-400">▶</span> 
              <span className="leading-relaxed">{s}</span>
            </div>
          ))}
        </div>
      ) : (
        <div className="text-gray-600 text-sm font-mono border-l-2 border-gray-800 pl-4">
          Awaiting input prompt...
        </div>
      )}
    </div>
  );
}
