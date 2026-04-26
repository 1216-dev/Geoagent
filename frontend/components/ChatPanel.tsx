"use client";
import { useState } from "react";
import { queryBackend } from "@/lib/api";

export default function ChatPanel({ setResult }: any) {
  const [input, setInput] = useState("");

  const handleSubmit = async () => {
    if (!input) return;
    try {
      const data = await queryBackend(input);
      setResult(data);
    } catch (e) {
      console.error(e);
      setResult({
        answer: "Error -> Connection Bridge Failed",
        reasoning_steps: ["Verify FastAPI is online...", "Check proxy routes..."]
      });
    }
  };

  return (
    <div className="p-4 bg-gray-900 border border-gray-700 rounded-lg shadow-lg text-white flex flex-col justify-end h-full">
      <div className="flex gap-2">
        <input
          className="border border-gray-600 p-2 w-full bg-gray-800 rounded focus:outline-none focus:ring-1 focus:ring-indigo-500 font-mono text-sm"
          value={input}
          onChange={(e) => setInput(e.target.value)}
          placeholder="Ask a question about the scene..."
          onKeyDown={(e) => e.key === 'Enter' && handleSubmit()}
        />
        <button 
            className="bg-indigo-600 hover:bg-indigo-500 px-6 py-2 rounded text-white font-medium transition-colors" 
            onClick={handleSubmit}
        >
            Execute
        </button>
      </div>
    </div>
  );
}
