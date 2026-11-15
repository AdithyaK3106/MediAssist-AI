import type { Metadata } from 'next';
import './globals.css';
import { ThemeProvider } from '@/context/ThemeContext';

export const metadata: Metadata = {
  title: 'MediAssist AI — WhatsApp Medical Specialist Channels',
  description: 'Desktop Medical AI Chatbot with 1:1 WhatsApp-Authentic Specialist Channels Architecture',
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en" suppressHydrationWarning>
      <body className="overflow-hidden select-none">
        <ThemeProvider>{children}</ThemeProvider>
      </body>
    </html>
  );
}
