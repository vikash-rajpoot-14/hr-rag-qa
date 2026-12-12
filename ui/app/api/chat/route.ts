// Proxies the browser to the FastAPI backend, so the backend URL stays
// server-side and no CORS setup is needed.

// Set in ui/.env.local. No NEXT_PUBLIC_ prefix, so it is never sent to the browser.
const API_URL = process.env.HR_RAG_API_URL ?? "http://localhost:8000";

export async function POST(request: Request) {
  const body = await request.text(); // forwarded as-is; FastAPI validates it
  try {
    const res = await fetch(`${API_URL}/chat`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body,
      signal: AbortSignal.timeout(60_000), // give up if the backend hangs
    });
    // Pass FastAPI's status and body straight through (incl. 422 validation errors).
    return new Response(await res.text(), {
      status: res.status,
      headers: { "Content-Type": res.headers.get("Content-Type") ?? "application/json" },
    });
  } catch {
    // Network error or timeout: the backend is down or unreachable.
    return Response.json(
      { detail: `Can't reach the HR assistant API at ${API_URL}. Is it running?` },
      { status: 502 },
    );
  }
}
