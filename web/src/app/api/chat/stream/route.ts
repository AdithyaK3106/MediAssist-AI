import { NextRequest, NextResponse } from 'next/server';
import { generateSpecialistReply } from '@/utils/specialistResponses';
import { ChannelId } from '@/types/chat';

const BACKEND_URL = process.env.BACKEND_URL || 'http://127.0.0.1:8000';

export async function POST(req: NextRequest) {
  try {
    const body = await req.json();
    const {
      message,
      channel_id = 'triage',
      session_id = 'user_session',
      latitude = 12.9716,
      longitude = 77.5946,
      language = 'en'
    } = body;

    if (!message || typeof message !== 'string') {
      return NextResponse.json({ error: 'Message text is required' }, { status: 400 });
    }

    // 1. Attempt streaming directly from FastAPI backend
    try {
      const controller = new AbortController();
      const timeoutId = setTimeout(() => controller.abort(), 30000); // 30s timeout

      const backendRes = await fetch(`${BACKEND_URL}/api/chat/stream`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({
          message,
          channel_id,
          session_id,
          latitude,
          longitude,
          language,
        }),
        signal: controller.signal,
      });

      clearTimeout(timeoutId);

      if (backendRes.ok && backendRes.body) {
        return new Response(backendRes.body, {
          headers: {
            'Content-Type': 'text/event-stream',
            'Cache-Control': 'no-cache',
            'Connection': 'keep-alive',
          },
        });
      }
    } catch (backendError) {
      console.warn('FastAPI backend stream unreachable, using built-in clinical stream engine:', backendError);
    }

    // 2. Intelligent Built-in Fallback Streaming
    const fallbackReply = await generateSpecialistReply(channel_id as ChannelId, message, language as 'en' | 'hi');
    const isEmergency = Boolean(fallbackReply.is_emergency);
    const fullText = fallbackReply.text || 'Clinical assessment processed.';
    const words = fullText.match(/\S+|\s+/g) || [fullText];

    const stream = new ReadableStream({
      async start(controller) {
        const encoder = new TextEncoder();

        for (const word of words) {
          const payload = JSON.stringify({ type: 'token', content: word });
          controller.enqueue(encoder.encode(`data: ${payload}\n\n`));
          await new Promise((r) => setTimeout(r, 18));
        }

        const metaPayload = JSON.stringify({
          type: 'meta',
          status: isEmergency ? 'EMERGENCY_OVERRIDE' : 'SUCCESS',
          channel_id,
          referral_card: fallbackReply.referralCard || null,
          vitals_summary: fallbackReply.vitalsSummary || null,
          recommended_hospitals: null,
          citation: null,
          quick_replies: fallbackReply.quickReplies || null,
          is_emergency: isEmergency,
          source: 'local_clinical_engine'
        });
        controller.enqueue(encoder.encode(`data: ${metaPayload}\n\n`));
        controller.enqueue(encoder.encode('data: [DONE]\n\n'));
        controller.close();
      },
    });

    return new Response(stream, {
      headers: {
        'Content-Type': 'text/event-stream',
        'Cache-Control': 'no-cache',
        'Connection': 'keep-alive',
      },
    });
  } catch (err: any) {
    console.error('API Chat Stream route error:', err);
    return NextResponse.json(
      { error: 'Internal server error processing stream', details: err.message },
      { status: 500 }
    );
  }
}
