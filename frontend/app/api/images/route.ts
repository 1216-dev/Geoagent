export async function GET() {
  try {
    const r = await fetch("http://localhost:8000/images");
    const data = await r.json();
    return new Response(JSON.stringify(data), { headers: { "Content-Type": "application/json" } });
  } catch {
    return new Response(JSON.stringify({ scenes: ["room1", "room2"] }), { status: 200 });
  }
}
