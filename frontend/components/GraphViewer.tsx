"use client";
import dynamic from 'next/dynamic';
import React from 'react';

// react-cytoscapejs uses browser APIs (window), must be dynamically imported with ssr: false
// eslint-disable-next-line @typescript-eslint/no-explicit-any
const CytoscapeComponent = dynamic(() => import('react-cytoscapejs'), { ssr: false }) as any;

export default function GraphViewer({ data }: any) {
  const elements = data?.graph_path?.flatMap(([src, tgt]: any) => [
    { data: { id: src, label: src } },
    { data: { id: tgt, label: tgt } },
    { data: { source: src, target: tgt } }
  ]) || [];

  return (
    <div className="p-2 h-full w-full bg-gray-900 border border-gray-700 rounded-lg shadow-lg relative overflow-hidden">
      <div className="absolute top-4 left-4 text-xs font-bold tracking-widest text-indigo-400 z-10 font-mono">
        TOPOLOGICAL VIEW
      </div>
      {elements.length > 0 ? (
        <CytoscapeComponent
          elements={elements}
          style={{ width: "100%", height: "100%" }}
          layout={{ name: 'breadthfirst', directed: true }}
          stylesheet={[
            {
              selector: 'node',
              style: {
                'label': 'data(label)',
                'background-color': '#6366f1',
                'color': '#fff',
                'text-valign': 'top',
                'text-halign': 'center',
                'text-margin-y': -8,
                'font-size': '12px',
                'width': 24,
                'height': 24
              }
            },
            {
              selector: 'edge',
              style: {
                'line-color': '#4b5563',
                'target-arrow-color': '#4b5563',
                'target-arrow-shape': 'triangle',
                'curve-style': 'bezier'
              }
            }
          ]}
        />
      ) : (
        <div className="flex items-center justify-center h-full text-gray-600 font-mono text-sm border-2 border-dashed border-gray-800 m-4 rounded">
          {'// no active paths'}
        </div>
      )}
    </div>
  );
}
