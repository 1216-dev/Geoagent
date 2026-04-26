export async function POST(req: Request) {
  try {
    const body = await req.json();
    const response = await fetch("http://localhost:8000/query", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (!response.ok) {
      return new Response(JSON.stringify({ error: "Backend request failed" }), { status: response.status });
    }
    const data = await response.json();
    return new Response(JSON.stringify(data), {
      headers: { "Content-Type": "application/json" },
    });
  } catch {
    return new Response(JSON.stringify({ error: "Internal Proxy Error" }), { status: 500 });
  }
}
