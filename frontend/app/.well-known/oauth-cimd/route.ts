// app/.well-known/oauth-cimd/route.ts
// ---------------------------------------------------------------------------
// Client ID Metadata Document for "Sign in with Hugging Face".
// https://huggingface.co/docs/hub/oauth#automated-oauth-app-creation
//
// The browser uses "<this site>/.well-known/oauth-cimd" as its OAuth client ID
// (lib/hfAuth.ts). Hugging Face fetches this address to learn the app's name and
// where it may send people back to after they agree. No app registration and no
// secret: sign-in works on any public https deployment of this site.
//
// The origin comes from the request, so the document always names the address
// Hugging Face fetched it from (production or a public preview).
// ---------------------------------------------------------------------------

import { NextResponse, type NextRequest } from 'next/server';

export const dynamic = 'force-dynamic';

function publicOrigin(request: NextRequest): string {
  const host = request.headers.get('x-forwarded-host') || request.headers.get('host') || request.nextUrl.host;
  const proto = request.headers.get('x-forwarded-proto')?.split(',')[0]?.trim() || request.nextUrl.protocol.replace(':', '');
  return `${proto}://${host}`;
}

export function GET(request: NextRequest) {
  const origin = publicOrigin(request);
  return NextResponse.json(
    {
      client_id: `${origin}/.well-known/oauth-cimd`,
      client_name: 'Avatar Renderer',
      client_uri: origin,
      redirect_uris: [`${origin}/`],
      token_endpoint_auth_method: 'none',
    },
    { headers: { 'Cache-Control': 'public, max-age=300' } },
  );
}
