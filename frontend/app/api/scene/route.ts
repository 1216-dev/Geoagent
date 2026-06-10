const BACKEND = process.env.BACKEND_URL ?? "http://localhost:8000";

export async function GET(req: Request) {
  try {
    const { searchParams } = new URL(req.url);
    const scene = searchParams.get("scene") || "room2";
    const r = await fetch(`${BACKEND}/scene?scene=${scene}`);
    if (!r.ok) return new Response(JSON.stringify({ error: "Not found" }), { status: 404 });
    const data = await r.json();
    return new Response(JSON.stringify(data), { headers: { "Content-Type": "application/json" } });
  } catch {
    return new Response(JSON.stringify({ error: "proxy error" }), { status: 500 });
  }
}
