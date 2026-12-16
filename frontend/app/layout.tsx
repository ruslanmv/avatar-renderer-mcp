import type { Metadata } from 'next'
import { Inter } from 'next/font/google'
import './globals.css'
import { AuthProvider } from '../lib/auth'

const inter = Inter({ subsets: ['latin'], display: 'swap', variable: '--font-inter' })

const title = 'Avatar Renderer MCP — talking avatars from one picture'
const description =
  'Turn one picture and a script into a talking-avatar video. Open source, rendered on a Hugging Face GPU Space.'

// Vercel sets these at build time; the fallback is the production address.
const site = process.env.VERCEL_PROJECT_PRODUCTION_URL || process.env.VERCEL_URL || 'avatar-renderer-mcp.vercel.app'

export const metadata: Metadata = {
  metadataBase: new URL(`https://${site}`),
  title,
  description,
  openGraph: { title, description, type: 'website', images: ['/showcase/welcome.jpg'] },
}

export default function RootLayout({
  children,
}: {
  children: React.ReactNode
}) {
  return (
    <html lang="en" className={inter.variable}>
      <body className="font-sans">
        <AuthProvider>{children}</AuthProvider>
      </body>
    </html>
  )
}
