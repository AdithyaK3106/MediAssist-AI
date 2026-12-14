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

    // Try calling the FastAPI Python backend
    try {
      const controller = new AbortController();
      const timeoutId = setTimeout(() => controller.abort(), 30000); // 30s timeout for local LLM & BERT inference

      const backendRes = await fetch(`${BACKEND_URL}/api/chat`, {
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

      if (backendRes.ok) {
        const data = await backendRes.json();
        return NextResponse.json({
          ...data,
          source: 'fastapi_backend',
        });
      }
    } catch (backendError) {
      // Backend not running or timeout -> log and use intelligent built-in fallback
      console.warn('FastAPI backend connection warning (using built-in clinical engine):', backendError);
    }

    // Built-in intelligent clinical fallback engine
    const fallbackReply = await generateSpecialistReply(channel_id as ChannelId, message, language as 'en' | 'hi');
    const isEmergency = Boolean(fallbackReply.is_emergency);
    return NextResponse.json({
      status: isEmergency ? 'EMERGENCY_OVERRIDE' : 'SUCCESS',
      channel_id,
      message: fallbackReply.text || 'Clinical assessment processed.',
      referral_card: fallbackReply.referralCard || null,
      vitals_summary: fallbackReply.vitalsSummary || null,
      quick_replies: fallbackReply.quickReplies || null,
      is_emergency: isEmergency,
      clinicalAlert: isEmergency,
      source: 'local_clinical_engine',
    });
  } catch (err: any) {
    console.error('API Chat route error:', err);
    return NextResponse.json(
      { error: 'Internal server error processing message', details: err.message },
      { status: 500 }
    );
  }
}
