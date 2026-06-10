const BACKEND = process.env.BACKEND_URL ?? "http://localhost:8000";

export async function GET(_req: Request, { params }: { params: Promise<{ scene: string }> }) {
  try {
    const { scene } = await params;
    const r = await fetch(`${BACKEND}/pointcloud/${scene}`);
    if (!r.ok) return new Response(JSON.stringify({ error: "Not found" }), { status: 404 });
    const data = await r.json();
    return new Response(JSON.stringify(data), { headers: { "Content-Type": "application/json" } });
  } catch {
    return new Response(JSON.stringify({ error: "proxy error" }), { status: 500 });
  }
}
