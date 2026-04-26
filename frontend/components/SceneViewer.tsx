"use client";
import { Canvas } from "@react-three/fiber";
import { useState, useEffect } from "react";

function isWebGLAvailable() {
  try {
    const canvas = document.createElement("canvas");
    return !!(window.WebGLRenderingContext && (canvas.getContext("webgl") || canvas.getContext("experimental-webgl")));
  } catch (e) {
    return false;
  }
}

export default function SceneViewer() {
  const [hasWebGL, setHasWebGL] = useState<boolean | null>(null);

  useEffect(() => {
    setHasWebGL(isWebGLAvailable());
  }, []);

  return (
    <div className="h-full w-full bg-gray-950 border border-gray-700 rounded-lg shadow-lg relative overflow-hidden flex items-center justify-center">
        <div className="absolute top-4 left-4 text-xs font-bold tracking-widest text-indigo-400 z-10 font-mono">
            3D SPATIAL VIEW
        </div>
        
        {hasWebGL === null ? null : hasWebGL ? (
            <Canvas>
              <ambientLight intensity={0.5} />
              <directionalLight position={[10, 10, 5]} intensity={1} />
              <mesh rotation={[0.5, 0.5, 0]}>
                <boxGeometry args={[2, 2, 2]} />
                <meshStandardMaterial color="#6366f1" />
              </mesh>
            </Canvas>
        ) : (
            <div className="text-gray-500 font-mono text-sm border-2 border-dashed border-gray-800 m-8 p-4 rounded text-center">
              Cannot render 3D Object Data.<br/>WebGL Context Disabled (Sandbox Mode).
            </div>
        )}
    </div>
  );
}
