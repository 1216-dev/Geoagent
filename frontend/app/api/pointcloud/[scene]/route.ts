export async function GET(_req: Request, { params }: { params: { scene: string } }) {
  try {
    const r = await fetch(`http://localhost:8000/pointcloud/${params.scene}`);
    if (!r.ok) return new Response(JSON.stringify({ error: "Not found" }), { status: 404 });
    const data = await r.json();
    return new Response(JSON.stringify(data), { headers: { "Content-Type": "application/json" } });
  } catch {
    return new Response(JSON.stringify({ error: "proxy error" }), { status: 500 });
  }
}
